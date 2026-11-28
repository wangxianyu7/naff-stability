"""naff_stability: frequency-analysis chaos indicator for N-body posteriors.

Builds REBOUND simulations from orbital-element samples, integrates with a
symplectic SABA scheme (+ optional 1PN GR), extracts dominant frequencies of
Poincare variables z=e*exp(i*varpi) and xi=sin(i/2)*exp(i*Omega) via PyNAFF
in two consecutive time windows, and reports the Laskar (1993) chaos
indicator D = |f1-f2|/<f>. log10 D < -6 is conventionally stable.
"""
from .core import (
    StabilityConfig,
    PlanetIC,
    SystemIC,
    build_sim,
    naff_stability_one,
)
from .sweep import run_sweep, aggregate

__version__ = "0.1.0"
__all__ = [
    "StabilityConfig",
    "PlanetIC",
    "SystemIC",
    "build_sim",
    "naff_stability_one",
    "run_sweep",
    "aggregate",
]
