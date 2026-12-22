"""Core single-simulation NAFF stability routine.

The user hands in a fully-configured ``rebound.Simulation`` (particles added,
integrator + dt chosen, REBOUNDx extras attached if wanted). This module only
does the frequency-analysis chaos indicator of Stalport et al. 2022 (A&A 664,
A53, Eq. 1), computed on the MEAN LONGITUDES:

    NAFF = max_j log10( |n_j,2 - n_j,1| / n_j,0 )

where n_j,1 and n_j,2 are the main NAFF frequencies of planet j's mean
longitude in two consecutive windows and n_j,0 is its initial Keplerian mean
motion. The signal is exp(i (lambda_j - n_j,0 t)), so NAFF sees only the slow
offset n - n_0 and the coarse output sampling does not alias the orbital
frequency.

Why not the secular variables z = e exp(i varpi), xi = sin(i/2) exp(i Omega):
their frequency drift has no plateau with window length (it falls roughly as
W^-2.8 for regular orbits), so a fixed threshold on it is not meaningful.
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np


DAY_PER_YR = 365.25
SEC_PER_YR = DAY_PER_YR * 86400.0


@dataclass(frozen=True)
class NaffConfig:
    """NAFF windowing + threshold settings.

    ``window_yr`` is the length of EACH of the two windows (total integration
    2 x window_yr). ``dt_sample_yr`` is the output sampling; the default
    1.5625 yr is Stalport et al. 2022's (20000 outputs over 31.25 kyr).

    ``n_terms_match``: half 2's frequency is the one of its strongest
    ``n_terms_match`` NAFF lines closest to half 1's main line. This prevents
    a peak-swap artifact when two lines have nearly equal amplitude.

    ``log10_threshold``: stable if NAFF is below it. -6 is a starting value;
    calibrate it on known-regular initial conditions of your own system.

    ``yr_in_sim_units`` left ``None`` auto-detects from ``sim.units``
    (supports day/yr/s). Set an explicit value if you use non-standard units.
    """
    window_yr: float = 25000.0
    dt_sample_yr: float = 1.5625
    n_terms_match: int = 5
    log10_threshold: float = -6.0
    yr_in_sim_units: Optional[float] = None


_TIME_UNIT_TO_YR = {
    "day": DAY_PER_YR, "days": DAY_PER_YR, "d": DAY_PER_YR,
    "yr": 1.0, "year": 1.0, "years": 1.0,
    "s": SEC_PER_YR, "sec": SEC_PER_YR, "second": SEC_PER_YR, "seconds": SEC_PER_YR,
}


def _detect_yr_in_sim(sim) -> float:
    """Return how many sim-time units equal 1 year, from ``sim.units['time']``.

    In REBOUND 4.x ``sim.units`` is a dict ``{'time','length','mass'}``.
    """
    try:
        u = sim.units
        t_unit = (u.get("time") if isinstance(u, dict) else u[0])
        t_unit = (t_unit or "").lower()
    except Exception:
        return DAY_PER_YR
    if t_unit in _TIME_UNIT_TO_YR:
        return _TIME_UNIT_TO_YR[t_unit]
    raise ValueError(
        f"sim.units time={t_unit!r} not auto-detectable; "
        f"set NaffConfig(yr_in_sim_units=...) explicitly.")


def _line_freqs(signal: np.ndarray, nterms: int) -> np.ndarray:
    """Signed NAFF line frequencies (cycles / sample), strongest first.

    Raises if PyNAFF finds no line.
    """
    import PyNAFF as pnf
    s = signal - signal.mean()
    r = pnf.naff(s, turns=s.size - 1, nterms=nterms, getFullSpectrum=True)
    r = np.atleast_2d(np.asarray(r, dtype=float))
    if r.size == 0:
        raise RuntimeError("PyNAFF returned no frequency")
    return r[:, 1]


def _matched_freqs(s1: np.ndarray, s2: np.ndarray, nterms: int):
    """Main line of half 1, and the closest of half 2's top ``nterms`` lines."""
    f1 = _line_freqs(s1, 1)[0]
    f2_all = _line_freqs(s2, nterms)
    f2 = f2_all[np.argmin(np.abs(f2_all - f1))]
    return float(f1), float(f2)


def _sample_lambda(sim, n_samples: int, dt_sim: float, n_planets: int):
    """Integrate through ``n_samples`` outputs; return (times, lambda[k, j])."""
    star = sim.particles[0]
    ts = sim.t + np.arange(n_samples) * dt_sim
    lam = np.empty((n_planets, n_samples))
    for j, t in enumerate(ts):
        sim.integrate(t)
        for k in range(n_planets):
            lam[k, j] = sim.particles[k + 1].orbit(primary=star).l
    return ts, lam


def _require_saba1064(sim):
    """NAFF is run only with SABA(10,6,4) (Blanes et al. 2013): its
    high-order, near-symplectic step keeps the mean-longitude frequencies free
    of integrator drift over the tens-of-kyr windows NAFF needs."""
    integrator = str(sim.integrator).lower()
    saba_type = str(sim.ri_saba.type) if integrator == "saba" else None
    if integrator != "saba" or saba_type != "10,6,4":
        raise ValueError(
            f"naff_stability needs sim.integrator = 'saba' with "
            f"sim.ri_saba.type = '10,6,4'; got integrator={integrator!r}, "
            f"type={saba_type!r}.")


def _mutual_inc_deg(o1, o2) -> float:
    c = (np.cos(o1.inc) * np.cos(o2.inc)
         + np.sin(o1.inc) * np.sin(o2.inc) * np.cos(o1.Omega - o2.Omega))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def naff_stability(sim, cfg: NaffConfig = NaffConfig()) -> dict:
    """Run the Stalport et al. 2022 mean-longitude NAFF indicator.

    The sim is integrated forward in place for 2 x ``cfg.window_yr``. It must
    already have its timestep, units, particles, and (optional) REBOUNDx
    forces set up, and use SABA(10,6,4) (``sim.integrator = "saba"``,
    ``sim.ri_saba.type = "10,6,4"``); anything else raises ValueError.

    Returns a dict with:
        naff             : max over planets of log10(|n2 - n1| / n0)
        naff_per_planet  : the same per planet
        n0, n1, n2       : initial Keplerian mean motion and the windows' mean
                           motions per planet (rad per sim time unit)
        stable           : status == "ok" and naff < cfg.log10_threshold
        status           : "ok", "integration_failed" (the integrator raised,
                           e.g. an escape or close encounter: treat as
                           unstable) or "naff_failed" (PyNAFF found no line:
                           undetermined, NOT unstable)
        initial          : starting-orbit observables captured BEFORE integration
    """
    # N_real, not len(sim.particles): variational particles (e.g. from
    # sim.init_megno()) are appended to sim.particles but are not planets.
    n = sim.N_real - 1
    if n < 1:
        raise ValueError("Simulation must have at least one planet (2+ particles).")
    _require_saba1064(sim)

    yr_in_sim = cfg.yr_in_sim_units if cfg.yr_in_sim_units is not None \
        else _detect_yr_in_sim(sim)
    dt_sim = cfg.dt_sample_yr * yr_in_sim
    n_half = int(round(cfg.window_yr / cfg.dt_sample_yr))

    star = sim.particles[0]
    orbits0 = [sim.particles[k + 1].orbit(primary=star) for k in range(n)]
    initial = {
        "e": [float(o.e) for o in orbits0],
        "a": [float(o.a) for o in orbits0],
        "P": [float(o.P) for o in orbits0],
        "inc_deg": [float(np.degrees(o.inc)) for o in orbits0],
        "Omega_deg": [float(np.degrees(o.Omega)) for o in orbits0],
        "omega_deg": [float(np.degrees(o.omega)) for o in orbits0],
    }
    if n >= 2:
        initial["mutual_inc_deg_1_2"] = _mutual_inc_deg(orbits0[0], orbits0[1])
    n0 = np.array([float(o.n) for o in orbits0])

    out = {"naff": np.inf, "naff_per_planet": np.full(n, np.inf),
           "n0": n0, "n1": np.full(n, np.nan), "n2": np.full(n, np.nan),
           "stable": False, "status": "integration_failed", "initial": initial}
    try:
        ts, lam = _sample_lambda(sim, 2 * n_half, dt_sim, n)
    except Exception:
        return out

    t = ts - ts[0]
    rad_per_sim = 2.0 * np.pi / dt_sim      # cycles/sample -> rad/sim time
    try:
        for k in range(n):
            s = np.exp(1j * (lam[k] - n0[k] * t))
            f1, f2 = _matched_freqs(s[:n_half], s[n_half:], cfg.n_terms_match)
            out["n1"][k] = n0[k] + f1 * rad_per_sim
            out["n2"][k] = n0[k] + f2 * rad_per_sim
    except Exception:
        out.update(naff=np.nan, naff_per_planet=np.full(n, np.nan),
                   status="naff_failed")
        return out

    per = np.log10(np.abs(out["n2"] - out["n1"]) / n0 + 1e-30)
    naff = float(per.max())
    out.update(naff=naff, naff_per_planet=per, status="ok",
               stable=bool(naff < cfg.log10_threshold))
    return out


def mean_anomaly_at_ref(P: float, e: float, omega: float, t_ref: float) -> float:
    """Convert a transit-conjunction epoch (true anom = pi/2 - omega at t = t_ref)
    to the mean anomaly at t = 0. All angles in radians."""
    f = np.pi / 2.0 - omega
    E = 2.0 * np.arctan(np.sqrt((1 - e) / (1 + e)) * np.tan(f / 2.0))
    M = E - e * np.sin(E)
    n = 2.0 * np.pi / P
    return (M - n * t_ref) % (2.0 * np.pi)
