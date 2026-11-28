"""Smoke test: 2-planet near-circular IC should produce finite D_max.

Skips cleanly if rebound/reboundx/PyNAFF are not installed in the test env.
"""
import pytest

pytest.importorskip("rebound")
pytest.importorskip("reboundx")
pytest.importorskip("PyNAFF")

from naff_stability import (
    PlanetIC, SystemIC, StabilityConfig, naff_stability_one,
)

MJUP = 9.5459e-4


def _tiny_cfg():
    return StabilityConfig(window_yr=200.0, n_pts=200, saba_type="10,6,4")


def test_builds_and_runs():
    ic = SystemIC(
        Mstar=1.0,
        planets=[
            PlanetIC(m=1.0 * MJUP, P=10.0, e=0.05, inc=0.01),
            PlanetIC(m=0.5 * MJUP, P=25.0, e=0.10, inc=0.05, Omega=0.3),
        ],
    )
    res = naff_stability_one(ic, _tiny_cfg())
    assert "D_max" in res
    assert "stable" in res
    assert res["D_max"] >= 0.0


def test_config_defaults():
    cfg = StabilityConfig()
    assert cfg.saba_type == "10,6,4"
    assert cfg.use_gr is True
    assert cfg.log10_D_threshold == -6.0
