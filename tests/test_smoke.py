"""Smoke + numerical tests for naff_stability.

Skips cleanly if rebound/reboundx/PyNAFF are not installed in the test env.
"""
import numpy as np
import pytest

rebound = pytest.importorskip("rebound")
reboundx = pytest.importorskip("reboundx")
pytest.importorskip("PyNAFF")

from naff_stability import NaffConfig, naff_stability, run_sweep
from naff_stability.core import _detect_yr_in_sim, _matched_freqs

MJUP = 9.5459e-4


def _tiny_cfg(**kw):
    kw.setdefault("window_yr", 1000.0)
    return NaffConfig(**kw)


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
        sim._rebx = rebx
    return sim


def test_builds_and_runs():
    res = naff_stability(_two_planet_sim(), _tiny_cfg())
    assert {"naff", "naff_per_planet", "n0", "n1", "n2", "stable",
            "status", "initial"} <= set(res)
    assert res["status"] == "ok"
    assert len(res["naff_per_planet"]) == 2
    assert res["naff"] == pytest.approx(max(res["naff_per_planet"]))
    assert "mutual_inc_deg_1_2" in res["initial"]


def test_mean_motions_near_keplerian():
    # The measured mean motions are the initial Keplerian ones plus a small
    # secular offset, so the signal's slow frequency was recovered.
    res = naff_stability(_two_planet_sim(), _tiny_cfg())
    rel = np.abs(res["n1"] - res["n0"]) / res["n0"]
    assert np.all(rel < 1e-2)


def test_no_gr_still_runs():
    res = naff_stability(_two_planet_sim(use_gr=False), _tiny_cfg())
    assert res["status"] == "ok"


def test_regular_2planet_low_naff():
    # Nearly circular, well separated: clearly regular.
    res = naff_stability(_two_planet_sim(P1=10.0, P2=100.0,
                                         e1=0.001, e2=0.001,
                                         inc1=1e-4, inc2=1e-4),
                         _tiny_cfg(window_yr=2000.0))
    assert res["naff"] < -6.0, f"regular IC gave NAFF = {res['naff']:.2f}"
    assert res["stable"]


def test_line_matching_avoids_peak_swap():
    # Two lines of nearly equal amplitude whose order swaps between halves:
    # the unmatched main-line difference would be 0.35 cycles/sample.
    n = 4000
    j = np.arange(n)
    a = np.exp(2j * np.pi * 0.364 * j) + 0.99 * np.exp(2j * np.pi * 0.014 * j)
    b = 0.99 * np.exp(2j * np.pi * 0.364 * j) + np.exp(2j * np.pi * 0.014 * j)
    f1, f2 = _matched_freqs(a, b, 5)
    assert abs(f2 - f1) < 1e-6


def test_config_defaults():
    cfg = NaffConfig()
    assert cfg.window_yr == 25000.0
    assert cfg.dt_sample_yr == 1.5625
    assert cfg.n_terms_match == 5
    assert cfg.log10_threshold == -6.0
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
    assert out1["N_ok"] == 3
    assert "meta_label" in out1 and "meta_P2" in out1
    assert list(out1["meta_P2"]) == [50.0, 80.0, 120.0]

    # Resume: run again, nothing should re-compute.
    out2 = run_sweep(samples, mk, cfg, outdir=str(tmp_path / "s1"), ncpu=1)
    assert out2["N_total"] == 3
    assert np.allclose(out1["naff"], out2["naff"])


def test_variational_particles_are_not_planets():
    # init_megno() appends variational particles to sim.particles.
    sim = _two_planet_sim(use_gr=False)
    sim.integrator = "whfast"   # SABA does not support variational particles
    sim.init_megno()
    res = naff_stability(sim, _tiny_cfg())
    assert res["status"] == "ok"
    assert len(res["naff_per_planet"]) == 2
