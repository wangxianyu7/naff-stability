"""validate_standardmap.py -- Chirikov standard map, NAFF-layer-only check.

No REBOUND, no physics -- just iterate the standard map directly and run
its complex Poincare signal z_n = exp(i x_n) through naff_stability's
_main_freq. Compare two consecutive windows: regular orbits give a tiny
frequency drift D, chaotic orbits give a large one. Chirikov's critical
K_c ~ 0.9716 is the transition.

This isolates the NAFF layer (PyNAFF wrapper + two-window drift) from the
N-body integration layer, so a failure here points at the NAFF call, not
at rebound/REBOUNDx.

References:
  Chirikov 1979, Phys. Rep. 52, 263 (the map itself)
  Laskar 1993, Physica D 67, 257 (NAFF + standard-map benchmark)

Runs in <10 seconds.
"""
import numpy as np

from naff_stability.core import _main_freq


def standard_map(x0: float, p0: float, K: float, N: int):
    """Iterate the Chirikov standard map N times from (x0, p0)."""
    x = np.empty(N)
    p = np.empty(N)
    x[0], p[0] = x0, p0
    for n in range(N - 1):
        p[n + 1] = p[n] + K * np.sin(x[n])
        x[n + 1] = (x[n] + p[n + 1]) % (2.0 * np.pi)
    return x, p


def chaos_D(x0: float, p0: float, K: float, N_total: int = 4000) -> float:
    """Two-window NAFF frequency drift for one standard-map orbit.

    Signal is z_n = exp(i x_n). Runs the SAME _main_freq helper the rest of
    naff_stability uses, so this is a direct check of that NAFF layer.
    """
    x, _p = standard_map(x0, p0, K, N_total)
    half = N_total // 2
    z1 = np.exp(1j * x[:half])
    z2 = np.exp(1j * x[half:])
    f1 = _main_freq(z1, n_pts=half, window_yr=1.0)
    f2 = _main_freq(z2, n_pts=half, window_yr=1.0)
    if not (np.isfinite(f1) and np.isfinite(f2)):
        return np.inf
    return abs(f1 - f2) / (0.5 * abs(f1 + f2) + 1e-30)


# K_c ~ 0.9716 is the Chirikov critical value for destruction of the last
# rotational KAM torus. Below: KAM intact, orbits regular. Above: global
# chaotic sea starts spanning the full torus.
CASES = [
    # (K,    x0,   p0,   expected,  (log10 D_lo, log10 D_hi))
    (0.30, 1.0, 0.40, "regular", (-np.inf, -3.0)),  # well below K_c, deep KAM
    (0.80, 2.0, 0.30, "regular", (-np.inf, -3.0)),  # still below K_c
    (0.95, 3.0, 0.10, "regular", (-np.inf, -3.0)),  # just below K_c (KAM nearly broken)
    (1.50, 1.0, 1.50, "chaotic", (-2.0, np.inf)),   # above K_c, in chaotic sea
    (2.50, 1.0, 0.05, "chaotic", (-2.0, np.inf)),   # well into chaotic sea
    (5.00, 1.0, 0.00, "chaotic", (-2.0, np.inf)),   # deep chaos
]


def main():
    N = 4000
    hdr = f"{'K':>5} {'x0':>5} {'p0':>5} {'expect':>8} {'logD':>8}  {'range':<14}  verdict"
    print(hdr)
    print("-" * len(hdr))
    passed = 0
    for K, x0, p0, kind, (lo, hi) in CASES:
        D = chaos_D(x0, p0, K, N_total=N)
        logD = np.log10(D + 1e-30) if np.isfinite(D) else np.inf
        ok = lo <= logD <= hi
        passed += ok
        lo_s = f"{lo:>6.2f}" if np.isfinite(lo) else "  -inf"
        hi_s = f"{hi:>5.2f}" if np.isfinite(hi) else " +inf"
        logD_s = f"{logD:>8.2f}" if np.isfinite(logD) else "    +inf"
        print(f"{K:>5.2f} {x0:>5.2f} {p0:>5.2f} {kind:>8} {logD_s}  [{lo_s},{hi_s}]  "
              f"{'PASS' if ok else 'FAIL'}")
    print("-" * len(hdr))
    print(f"{passed}/{len(CASES)} passed  (Chirikov K_c = 0.9716)")
    return 0 if passed == len(CASES) else 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
