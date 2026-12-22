"""megno_comparison.py -- the REBOUND MEGNO stability-map example, one to one,
with the mean-longitude NAFF indicator computed on the same grid.

REBOUND example reproduced exactly:
    https://rebound.hanno-rein.de/ipython_examples/Megno/
Star (m=1) + Jupiter-like planet (m=0.000954, a=5.204, e=0.048, M=0.600,
omega=0.257) + Saturn-like planet (m=0.000285, M=0.871, omega=1.616) whose
(a, e) is scanned on an 80 x 80 grid, a in [7, 10], e in [0, 0.5].
G = 1 units (time unit = yr / 2 pi), WHFast, dt = 5, exit_max_distance = 20,
500 yr. MEGNO = sim.megno(); an escape returns 10, as in the original.

NAFF: a separate, identical simulation per grid point (no variational
particles), run twice:
  (1) for the SAME 500 yr as MEGNO, i.e. two 250-yr windows (one to one);
  (2) for the package default, two 25-kyr windows (Stalport+2022-like).
500 yr covers only ~20 orbits of the outer planet and a small fraction of a
secular cycle, so in (1) even regular orbits change their mean motion between
the halves and NAFF cannot drop below about -4 to -5; (2) is the fair setting.
The output sampling is 2 timesteps (10 code units = 1.59 yr), so every output
falls exactly on a timestep and WHFast's constant step is kept, the same reason
the original uses exact_finish_time=0. An escape is status
"integration_failed" (unstable), drawn at the top of the colour scale.

Output: megno_comparison.png (MEGNO | NAFF 500 yr | NAFF 2 x 25 kyr |
NAFF 2 x 25 kyr vs MEGNO) and megno_comparison.npz. About 5 min on 6 cores.
usage: python megno_comparison.py [NCPU]
"""
import sys
from multiprocessing import Pool

import numpy as np
import rebound

from naff_stability import NaffConfig, naff_stability

NGRID = 80
PAR_A = np.linspace(7.0, 10.0, NGRID)
PAR_E = np.linspace(0.0, 0.5, NGRID)
YR = 2.0 * np.pi                      # code time units per year (G = 1)
DT = 5.0
T_END = 5e2 * 2.0 * np.pi             # 500 yr, as in the original
CFG_500 = NaffConfig(window_yr=250.0, dt_sample_yr=2 * DT / YR, yr_in_sim_units=YR)
CFG_50K = NaffConfig(window_yr=25000.0, dt_sample_yr=2 * DT / YR, yr_in_sim_units=YR)


def build(a, e):
    sim = rebound.Simulation()
    sim.integrator = "whfast"
    sim.dt = DT
    sim.add(m=1.)  # Star
    sim.add(m=0.000954, a=5.204, M=0.600, omega=0.257, e=0.048)
    sim.add(m=0.000285, a=a, M=0.871, omega=1.616, e=e)
    sim.move_to_com()
    sim.exit_max_distance = 20.
    return sim


def megno(par):
    """The REBOUND example's simulation(par), unchanged."""
    a, e = par
    sim = build(a, e)
    sim.init_megno()
    try:
        sim.integrate(T_END, exact_finish_time=0)
        return sim.megno()
    except rebound.Escape:
        return 10.


def naff(par, cfg):
    a, e = par
    res = naff_stability(build(a, e), cfg)
    return res["naff"], res["status"]


def one(par):
    return (megno(par),) + naff(par, CFG_500) + naff(par, CFG_50K)


def main(ncpu=6):
    parameters = [(a, e) for e in PAR_E for a in PAR_A]
    with Pool(ncpu) as pool:
        out = pool.map(one, parameters, chunksize=40)
    grid = lambda k, dt=float: np.array([o[k] for o in out], dtype=dt).reshape(NGRID, NGRID)
    meg = grid(0)
    nf5, st5 = grid(1), grid(2, str)
    nf50, st50 = grid(3), grid(4, str)
    np.savez("megno_comparison.npz", a=PAR_A, e=PAR_E, megno=meg,
             naff_500yr=nf5, status_500yr=st5, naff_50kyr=nf50, status_50kyr=st50)

    import matplotlib.pyplot as plt
    extent = [PAR_A.min(), PAR_A.max(), PAR_E.min(), PAR_E.max()]
    kw = dict(interpolation="none", cmap="RdYlGn_r", origin="lower",
              aspect="auto", extent=extent)
    fig, axs = plt.subplots(2, 2, figsize=(12, 9))
    axs = axs.ravel()
    im = axs[0].imshow(meg, vmin=1.9, vmax=4, **kw)
    fig.colorbar(im, ax=axs[0]).set_label(r"MEGNO $\langle Y \rangle$")
    axs[0].set_title("MEGNO, 500 yr (REBOUND example)")
    for ax, nf, st, title in ((axs[1], nf5, st5, "NAFF, 2 x 250 yr (same 500 yr)"),
                              (axs[2], nf50, st50, "NAFF, 2 x 25 kyr (default)")):
        im = ax.imshow(np.where(st == "integration_failed", 0.0, nf),
                       vmin=-8, vmax=0, **kw)
        fig.colorbar(im, ax=ax).set_label(
            r"NAFF $=\max_j \log_{10}|n_{j,2}-n_{j,1}|/n_{j,0}$")
        ax.set_title(title + f"; escapes {(st == 'integration_failed').sum()}")
    for ax in axs[:3]:
        ax.set_xlabel("semi-major axis $a$")
        ax.set_ylabel("eccentricity $e$")
    ok = (st50 == "ok") & (meg != 10.)
    axs[3].scatter(meg[ok], nf50[ok], s=3, c="0.3")
    axs[3].set_xscale("log")
    axs[3].set_xlabel(r"MEGNO $\langle Y \rangle$ (500 yr)")
    axs[3].set_ylabel("NAFF (2 x 25 kyr)")
    axs[3].axvline(2.0, color="0.6", lw=1, ls="--")
    axs[3].axhline(CFG_50K.log10_threshold, color="0.6", lw=1, ls=":")
    axs[3].set_title(f"{ok.sum()} points stable over both runs' integration")
    fig.tight_layout()
    fig.savefig("megno_comparison.png", dpi=150)
    print(f"MEGNO escapes {(meg == 10.).sum()}; NAFF escapes 500 yr "
          f"{(st5 == 'integration_failed').sum()}, 50 kyr {(st50 == 'integration_failed').sum()}; "
          f"naff_failed {(st5 == 'naff_failed').sum()}/{(st50 == 'naff_failed').sum()}")
    reg = (meg < 2.2) & ok
    print(f"MEGNO<2.2 points: NAFF(500 yr) median {np.median(nf5[reg]):.2f}, "
          f"NAFF(50 kyr) median {np.median(nf50[reg]):.2f}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 6)
