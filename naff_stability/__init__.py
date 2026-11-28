"""naff_stability: NAFF chaos indicator for a user-built rebound.Simulation.

Minimal API:

    from naff_stability import NaffConfig, naff_stability, run_sweep

    sim = rebound.Simulation()   # user builds the sim their own way
    ...                          # add particles, integrator, dt, GR, tides
    res = naff_stability(sim, NaffConfig())
"""
from .core import NaffConfig, naff_stability, mean_anomaly_at_ref
from .sweep import run_sweep, aggregate

__version__ = "0.3.0"
__all__ = [
    "NaffConfig",
    "naff_stability",
    "mean_anomaly_at_ref",
    "run_sweep",
    "aggregate",
]
