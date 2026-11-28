"""Smoke test: build a sim the rebound-native way and check NAFF runs.

Skips cleanly if rebound/reboundx/PyNAFF are not installed in the test env.
"""
import pytest

rebound = pytest.importorskip("rebound")
reboundx = pytest.importorskip("reboundx")
pytest.importorskip("PyNAFF")

from naff_stability import NaffConfig, naff_stability

MJUP = 9.5459e-4


def _tiny_cfg():
    return NaffConfig(window_yr=200.0, n_pts=200)


def _two_planet_sim(use_gr: bool = True):
    sim = rebound.Simulation()
    sim.units = ("day", "AU", "Msun")
    sim.add(m=1.0)
    sim.add(m=1.0 * MJUP, P=10.0, e=0.05, inc=0.01)
    sim.add(m=0.5 * MJUP, P=25.0, e=0.10, inc=0.05, Omega=0.3)
    sim.integrator = "saba"
    sim.ri_saba.type = "10,6,4"
    sim.dt = 10.0 / 25.0
    sim.move_to_com()
    if use_gr:
        rebx = reboundx.Extras(sim)
        gr = rebx.load_force("gr_potential")
        gr.params["c"] = 173.144632674
        rebx.add_force(gr)
    return sim


def test_builds_and_runs():
    res = naff_stability(_two_planet_sim(), _tiny_cfg())
    assert "D_max" in res and "stable" in res
    assert res["D_max"] >= 0.0
    assert len(res["f_z1"]) == 2
    assert "mutual_inc_deg_1_2" in res["initial"]


def test_no_gr_still_runs():
    res = naff_stability(_two_planet_sim(use_gr=False), _tiny_cfg())
    assert res["D_max"] >= 0.0


def test_config_defaults():
    cfg = NaffConfig()
    assert cfg.window_yr == 25000.0
    assert cfg.n_pts == 1500
    assert cfg.log10_D_threshold == -6.0
