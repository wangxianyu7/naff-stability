"""Smoke + numerical tests for naff_stability.

Skips cleanly if rebound/reboundx/PyNAFF are not installed in the test env.
"""
import tempfile

import numpy as np
import pytest

rebound = pytest.importorskip("rebound")
reboundx = pytest.importorskip("reboundx")
pytest.importorskip("PyNAFF")

from naff_stability import NaffConfig, naff_stability, run_sweep
from naff_stability.core import _detect_yr_in_sim

MJUP = 9.5459e-4


def _tiny_cfg(**kw):
    return NaffConfig(window_yr=1000.0, n_pts=400, **kw)


def _two_planet_sim(P1=10.0, P2=50.0, e1=0.01, e2=0.01, inc1=0.001, inc2=0.001,
                    Omega2=0.1, use_gr=True, units=("day", "AU", "Msun")):
    sim = rebound.Simulation()
    sim.units = units
    sim.add(m=1.0)
    sim.add(m=1.0 * MJUP, P=P1, e=e1, inc=inc1)
    sim.add(m=0.5 * MJUP, P=P2, e=e2, inc=inc2, Omega=Omega2)
    sim.integrator = "saba"
    sim.ri_saba.type = "10,6,4"
    sim.dt = P1 / 25.0
    sim.move_to_com()
    if use_gr:
        rebx = reboundx.Extras(sim)
        gr = rebx.load_force("gr_potential")
        gr.params["c"] = 173.144632674
        rebx.add_force(gr)
    return sim


def test_builds_and_runs():
    res = naff_stability(_two_planet_sim(), _tiny_cfg())
    assert set(("D_max", "stable", "f_z1", "f_z2", "initial")) <= set(res)
    assert res["D_max"] >= 0.0
    assert len(res["f_z1"]) == 2
    assert "mutual_inc_deg_1_2" in res["initial"]


def test_no_gr_still_runs():
    res = naff_stability(_two_planet_sim(use_gr=False), _tiny_cfg())
    assert res["D_max"] >= 0.0


def test_stable_2planet_low_D():
    # Nearly circular, well separated, no GR: should be clearly regular.
    res = naff_stability(_two_planet_sim(P1=10.0, P2=100.0,
                                         e1=0.001, e2=0.001,
                                         inc1=1e-4, inc2=1e-4),
                         _tiny_cfg(window_yr=2000.0, n_pts=600))
    assert np.log10(res["D_max"] + 1e-30) < -2.0, \
        f"stable IC gave log10 D = {np.log10(res['D_max']+1e-30):.2f}"


def test_config_defaults():
    cfg = NaffConfig()
    assert cfg.window_yr == 25000.0
    assert cfg.n_pts == 1500
    assert cfg.log10_D_threshold == -6.0
    assert cfg.yr_in_sim_units is None  # auto-detect


def test_detect_yr_from_units():
    assert _detect_yr_in_sim(_two_planet_sim(units=("day", "AU", "Msun"))) == 365.25
    assert _detect_yr_in_sim(_two_planet_sim(units=("yr", "AU", "Msun"))) == 1.0


def test_sweep_resume_and_metadata(tmp_path):
    def mk(sample):
        P2, label = sample
        sim = _two_planet_sim(P2=P2)
        return sim, {"label": label, "P2": P2}

    cfg = _tiny_cfg()
    samples = [(50.0, 1), (80.0, 2), (120.0, 3)]
    out1 = run_sweep(samples, mk, cfg, outdir=str(tmp_path / "s1"), ncpu=1)
    assert out1["N_total"] == 3
    assert "meta_label" in out1 and "meta_P2" in out1
    assert list(out1["meta_P2"]) == [50.0, 80.0, 120.0]

    # Resume: run again, nothing should re-compute.
    out2 = run_sweep(samples, mk, cfg, outdir=str(tmp_path / "s1"), ncpu=1)
    assert out2["N_total"] == 3
    assert np.allclose(out1["D_max"], out2["D_max"])
