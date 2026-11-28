"""Core single-simulation NAFF stability routine.

The user hands in a fully-configured ``rebound.Simulation`` (particles added,
integrator + dt chosen, REBOUNDx extras attached if wanted). This module only
does the NAFF chaos indicator: integrate through two consecutive windows,
extract dominant frequencies of the Poincare variables, report the drift.
"""
from dataclasses import dataclass
from typing import Tuple

import numpy as np


YR_IN_DAY = 365.25


@dataclass(frozen=True)
class NaffConfig:
    """NAFF windowing + threshold settings.

    Defaults match Masuda/jnkepler usage (2x25 kyr, 1500 pts, log10 D < -6).
    """
    window_yr: float = 25000.0
    n_pts: int = 1500
    naff_nterms: int = 1
    log10_D_threshold: float = -6.0
    yr_in_sim_units: float = YR_IN_DAY  # yr in whatever time unit the sim uses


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


def _sample_window(sim, cfg: NaffConfig, n_planets: int):
    """Integrate for one window and return per-planet complex signals.

    z_k  = e_k exp(i varpi_k)
    xi_k = sin(i_k / 2) exp(i Omega_k)
    """
    t_end_sim = sim.t + cfg.window_yr * cfg.yr_in_sim_units
    ts = np.linspace(sim.t, t_end_sim, cfg.n_pts)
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


def naff_stability(sim, cfg: NaffConfig = NaffConfig()) -> dict:
    """Run the two-window NAFF chaos indicator on a REBOUND simulation.

    The sim is integrated forward in place through two windows of length
    ``cfg.window_yr`` each. It must already have its integrator, timestep,
    units, particles, and (optional) REBOUNDx forces set up.

    Returns a dict with:
        D_max       : max over variables and planets of |f1-f2|/<|f1+f2|/2>
        stable      : log10(D_max) < cfg.log10_D_threshold
        f_z1, f_z2  : dominant frequencies (cycles/yr) per planet, windows 1 and 2
        f_xi1, f_xi2: same for xi
        initial     : starting-orbit observables captured BEFORE any integration
    """
    n = len(sim.particles) - 1
    if n < 1:
        raise ValueError("Simulation must have at least one planet (2+ particles).")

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
    """Convert a transit-conjunction epoch (true anom = pi/2 - omega at t = t_ref)
    to the mean anomaly at t = 0. All angles in radians."""
    f = np.pi / 2.0 - omega
    E = 2.0 * np.arctan(np.sqrt((1 - e) / (1 + e)) * np.tan(f / 2.0))
    M = E - e * np.sin(E)
    n = 2.0 * np.pi / P
    return (M - n * t_ref) % (2.0 * np.pi)
