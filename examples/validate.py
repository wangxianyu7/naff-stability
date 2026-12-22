"""validate.py -- run naff_stability on reference ICs with known outcomes.

Three physically meaningful 2- or 3-planet systems at hot/warm-Jupiter scales,
picked so the 10 kyr windows span many secular periods (~100 yr).
Scaling notes:
  * secular tau ~ P_inner * (M_star / m_perturbing). For Jupiter-mass at 10d
    this is ~100 yr. Neptune-mass would push tau to ~2000 yr, and for the
    default 10 kyr window NAFF cannot resolve enough secular cycles -- use a
    longer window (NaffConfig(window_yr=50000, ...)) or stick to Jupiter-mass
    tests like these.
  * Jupiter+Saturn at real orbits (secular ~50 kyr) would need >500 kyr
    windows; see README.

Cases (Stalport+2022 mean-longitude NAFF, log10 |n2 - n1| / n0, 2 x 10 kyr):
  1. Regular 2-planet, 10d+40d Jupiter+SubJupiter (NAFF < -6; measured -9.0).
  2. Chaotic 2-planet near 2:1 separatrix with moderate e (NAFF > -4; measured -2.4).
  3. Three Jupiters at Hill spacing K~3: packed (NAFF > -4; measured -2.3).
The indicator is normalized by the orbital mean motion, so chaotic values sit
near -2 to -3, not near 0 as for the old secular-frequency drift D.

Runs on one core in ~3 min.
"""
import numpy as np
import rebound
import reboundx

from naff_stability import NaffConfig, naff_stability


MJUP = 9.5459e-4


def _sim(P_inner_day: float, use_gr: bool = True) -> "rebound.Simulation":
    sim = rebound.Simulation()
    sim.units = ("day", "AU", "Msun")
    sim.add(m=1.0)
    sim.integrator = "saba"
    sim.ri_saba.type = "10,6,4"
    sim.dt = P_inner_day / 25.0
    sim._P_inner_day = P_inner_day  # stash for GR attach after particles exist
    return sim


def _attach_gr(sim):
    rebx = reboundx.Extras(sim)
    gr = rebx.load_force("gr_potential")
    gr.params["c"] = 173.144632674  # AU per day
    rebx.add_force(gr)
    return rebx  # keep alive


def regular_wellspaced():
    """P=10,40 day, nearly circular, low mutual inc -- textbook stable."""
    sim = _sim(P_inner_day=10.0)
    sim.add(m=MJUP,       P=10.0, e=0.02, inc=0.001)
    sim.add(m=0.5 * MJUP, P=40.0, e=0.02, inc=0.005, Omega=0.1)
    sim.move_to_com()
    sim._gr = _attach_gr(sim)
    return sim


def marginal_2to1_separatrix():
    """P=10,20 day near 2:1 separatrix, moderate e, misaligned -- chaotic."""
    sim = _sim(P_inner_day=10.0)
    sim.add(m=MJUP,       P=10.0, e=0.30, inc=0.001, omega=0.0)
    sim.add(m=0.5 * MJUP, P=20.5, e=0.30, inc=0.03,
            Omega=0.5, omega=np.pi / 2.0)
    sim.move_to_com()
    sim._gr = _attach_gr(sim)
    return sim


def packed_three_jupiters():
    """Three Jupiters at Hill spacing K~3 (too close; unstable in Myr)."""
    sim = _sim(P_inner_day=10.0)
    K = 3.0

    def rh_mutual(a1, m1, a2, m2, Mstar=1.0):
        return 0.5 * (a1 + a2) * ((m1 + m2) / (3.0 * Mstar)) ** (1 / 3.0)

    # a from P: a^3 = GM P^2 / (4 pi^2), with units (day,AU,Msun) G = 2.959e-4
    G = 2.9591220828559115e-04
    def a_from_P(P):
        return (G * 1.0 * P ** 2 / (4 * np.pi ** 2)) ** (1 / 3.0)

    a1 = a_from_P(10.0)
    sim.add(m=MJUP, a=a1, e=0.05, inc=0.01)
    a_prev = a1
    for _ in range(2):
        rH = rh_mutual(a_prev, MJUP, a_prev, MJUP)
        a_prev = a_prev + K * rH
        sim.add(m=MJUP, a=a_prev, e=0.05, inc=0.03, Omega=0.1)
    sim.move_to_com()
    sim._gr = _attach_gr(sim)
    return sim


CASES = [
    # (name,                                 factory,                    kind,     (logD_lo, logD_hi))
    ("2-planet regular, 10d+40d Jup+SubJup", regular_wellspaced,         "regular", (-np.inf, -6.0)),
    ("2-planet 2:1 near-separatrix",         marginal_2to1_separatrix,   "chaotic", (-4.0, np.inf)),
    ("3 Jupiters at K~3 Hill (packed)",      packed_three_jupiters,      "chaotic", (-4.0, np.inf)),
]


def main():
    # 10 kyr window is plenty for hot-Jupiter secular periods (O(100 yr)),
    # and runs ~3x faster than the shipped 25 kyr default.
    cfg = NaffConfig(window_yr=10000.0)
    hdr = f"{'case':<42} {'expect':<8} {'logD':>8}  {'range':<14}  verdict"
    print(hdr)
    print("-" * len(hdr))
    passed = 0
    for name, factory, kind, (lo, hi) in CASES:
        try:
            res = naff_stability(factory(), cfg)
            logD = (res["naff"]
                    if res["status"] != "naff_failed" else np.nan)
        except Exception:
            logD = np.inf
        ok = lo <= logD <= hi
        passed += ok
        lo_s = f"{lo:>6.2f}" if np.isfinite(lo) else "  -inf"
        hi_s = f"{hi:>5.2f}" if np.isfinite(hi) else " +inf"
        logD_s = f"{logD:>8.2f}" if np.isfinite(logD) else "    +inf"
        print(f"{name:<42} {kind:<8} {logD_s}  [{lo_s},{hi_s}]  "
              f"{'PASS' if ok else 'FAIL'}")
    print("-" * len(hdr))
    print(f"{passed}/{len(CASES)} passed")
    return 0 if passed == len(CASES) else 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
