"""Core single-sample NAFF stability routine."""
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


YR_IN_DAY = 365.25


@dataclass(frozen=True)
class StabilityConfig:
    """Integrator + NAFF settings. Defaults match Masuda-style jnkepler usage."""
    integrator: str = "saba"
    saba_type: str = "10,6,4"
    dt: Optional[float] = None
    dt_frac: float = 25.0
    use_gr: bool = True
    gr_c: float = 173.144632674
    window_yr: float = 25000.0
    n_pts: int = 1500
    naff_nterms: int = 1
    log10_D_threshold: float = -6.0
    units: Tuple[str, str, str] = ("day", "AU", "Msun")


@dataclass
class PlanetIC:
    """Orbital elements for one planet. All angles in radians. m in Msun."""
    m: float
    P: float
    e: float = 0.0
    inc: float = 0.0
    Omega: float = 0.0
    omega: float = 0.0
    M: float = 0.0


@dataclass
class SystemIC:
    """A star plus an ordered list of planets (inner to outer is conventional)."""
    Mstar: float
    planets: List[PlanetIC] = field(default_factory=list)


def build_sim(ic: SystemIC, cfg: StabilityConfig):
    """Construct a REBOUND simulation with optional reboundx 1PN GR."""
    import rebound
    sim = rebound.Simulation()
    sim.units = cfg.units
    sim.add(m=ic.Mstar)
    for p in ic.planets:
        sim.add(m=p.m, P=p.P, e=p.e, inc=p.inc,
                Omega=p.Omega, omega=p.omega, M=p.M)
    sim.integrator = cfg.integrator
    if cfg.integrator == "saba":
        sim.ri_saba.type = cfg.saba_type
    if cfg.dt is not None:
        sim.dt = cfg.dt
    else:
        P_inner = min(p.P for p in ic.planets)
        sim.dt = P_inner / cfg.dt_frac
    sim.move_to_com()
    if cfg.use_gr:
        import reboundx
        rebx = reboundx.Extras(sim)
        gr = rebx.load_force("gr_potential")
        gr.params["c"] = cfg.gr_c
        rebx.add_force(gr)
    return sim


def _main_freq(signal: np.ndarray, n_pts: int, window_yr: float, nterms: int = 1) -> float:
    """Dominant NAFF frequency (cycles / yr) of a complex signal."""
    import PyNAFF as pnf
    dt_yr = window_yr / n_pts
    s = signal - signal.mean()
    try:
        r = pnf.naff(s, turns=n_pts - 1, nterms=nterms, getFullSpectrum=True)
        return abs(r[0][1]) / dt_yr
    except Exception:
        try:
            r = pnf.naff(np.real(s), turns=n_pts - 1, nterms=nterms)
            return abs(r[0][1]) / dt_yr
        except Exception:
            return np.nan


def _sample_window(sim, cfg: StabilityConfig, n_planets: int):
    """Integrate for one window and return z_i[t], xi_i[t] per planet."""
    ts = np.linspace(0.0, cfg.window_yr * YR_IN_DAY, cfg.n_pts) + sim.t
    z = [np.empty(cfg.n_pts, dtype=complex) for _ in range(n_planets)]
    xi = [np.empty(cfg.n_pts, dtype=complex) for _ in range(n_planets)]
    star = sim.particles[0]
    try:
        for j, t in enumerate(ts):
            sim.integrate(t)
            for k in range(n_planets):
                o = sim.particles[k + 1].orbit(primary=star)
                varpi = o.omega + o.Omega
                z[k][j] = o.e * np.exp(1j * varpi)
                xi[k][j] = np.sin(o.inc / 2.0) * np.exp(1j * o.Omega)
    except Exception:
        return None
    return z, xi


def _mutual_inc_deg(o1, o2) -> float:
    c = (np.cos(o1.inc) * np.cos(o2.inc)
         + np.sin(o1.inc) * np.sin(o2.inc) * np.cos(o1.Omega - o2.Omega))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def naff_stability_one(ic: SystemIC, cfg: StabilityConfig) -> dict:
    """Run the two-window NAFF stability test on one IC.

    Returns dict with:
        D_max       : chaos indicator max_over_variables |f1-f2|/<f>
        stable      : bool (log10 D_max < cfg.log10_D_threshold)
        f_z1, f_z2  : dominant frequencies per planet, window 1 and 2
        f_xi1, f_xi2: same for xi
        initial     : starting-orbit observables (per planet + 1-2 mutual inc)
    """
    sim = build_sim(ic, cfg)
    n = len(ic.planets)
    star = sim.particles[0]
    orbits0 = [sim.particles[k + 1].orbit(primary=star) for k in range(n)]
    initial = {
        "e": [float(o.e) for o in orbits0],
        "inc_deg": [float(np.degrees(o.inc)) for o in orbits0],
        "Omega_deg": [float(np.degrees(o.Omega)) for o in orbits0],
        "omega_deg": [float(np.degrees(o.omega)) for o in orbits0],
    }
    if n >= 2:
        initial["mutual_inc_deg_1_2"] = _mutual_inc_deg(orbits0[0], orbits0[1])

    out = {"D_max": np.inf, "stable": False, "initial": initial}
    s1 = _sample_window(sim, cfg, n)
    if s1 is None:
        return out
    s2 = _sample_window(sim, cfg, n)
    if s2 is None:
        return out
    z1, xi1 = s1
    z2, xi2 = s2

    f_z1 = [_main_freq(z1[k], cfg.n_pts, cfg.window_yr, cfg.naff_nterms) for k in range(n)]
    f_z2 = [_main_freq(z2[k], cfg.n_pts, cfg.window_yr, cfg.naff_nterms) for k in range(n)]
    f_xi1 = [_main_freq(xi1[k], cfg.n_pts, cfg.window_yr, cfg.naff_nterms) for k in range(n)]
    f_xi2 = [_main_freq(xi2[k], cfg.n_pts, cfg.window_yr, cfg.naff_nterms) for k in range(n)]

    Ds = []
    for k in range(n):
        for a, b in ((f_z1[k], f_z2[k]), (f_xi1[k], f_xi2[k])):
            if not (np.isfinite(a) and np.isfinite(b)):
                Ds.append(np.inf)
            else:
                Ds.append(abs(a - b) / (0.5 * abs(a + b) + 1e-30))
    D_max = float(max(Ds))
    out.update(D_max=D_max,
               stable=bool(np.log10(D_max + 1e-30) < cfg.log10_D_threshold),
               f_z1=f_z1, f_z2=f_z2, f_xi1=f_xi1, f_xi2=f_xi2)
    return out


def mean_anomaly_at_ref(P: float, e: float, omega: float, t_ref: float) -> float:
    """Convert transit epoch t_ref (time of inferior conjunction, true anom = pi/2 - omega)
    to mean anomaly at t=0. Radians."""
    f = np.pi / 2.0 - omega
    E = 2.0 * np.arctan(np.sqrt((1 - e) / (1 + e)) * np.tan(f / 2.0))
    M = E - e * np.sin(E)
    n = 2.0 * np.pi / P
    return (M - n * t_ref) % (2.0 * np.pi)
