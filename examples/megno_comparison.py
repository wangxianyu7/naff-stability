"""megno_comparison.py -- the REBOUND MEGNO stability-map example, one to one,
next to the mean-longitude NAFF indicator on the same grid.

REBOUND example reproduced exactly:
    https://rebound.hanno-rein.de/ipython_examples/Megno/
Star (m=1) + Jupiter-like planet (m=0.000954, a=5.204, e=0.048, M=0.600,
omega=0.257) + Saturn-like planet (m=0.000285, M=0.871, omega=1.616) whose
(a, e) is scanned on an 80 x 80 grid, a in [7, 10], e in [0, 0.5].
G = 1 units (time unit = yr / 2 pi), WHFast, dt = 5, exit_max_distance = 20,
500 yr. MEGNO = sim.megno(); an escape returns 10, as in the original.

NAFF: a separate simulation per grid point with the same initial conditions
and dt, but integrated with SABA(10,6,4), which naff_stability requires (MEGNO
keeps the original WHFast: SABA does not support variational particles), over
two 25-kyr windows (50 kyr in total). NAFF needs each window to
span several secular periods (thousands of years here); over the 500 yr MEGNO
uses, even regular orbits change their mean motion between the halves. The
output sampling is 2 timesteps (10 code units = 1.59 yr), so every output falls
exactly on a timestep and WHFast's constant step is kept, the same reason the
original uses exact_finish_time=0 for WHFast. An escape (status "integration_failed") is
drawn at the top of the colour scale.

Output: megno_comparison.png (MEGNO 500 yr | NAFF 2 x 25 kyr) and
megno_comparison.npz. About 3 min on 6 cores.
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
CFG = NaffConfig(window_yr=25000.0, dt_sample_yr=2 * DT / YR, yr_in_sim_units=YR)


def build(a, e, integrator="whfast"):
    sim = rebound.Simulation()
    sim.integrator = integrator
    if integrator == "saba":
        sim.ri_saba.type = "10,6,4"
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


def naff(par):
    a, e = par
    res = naff_stability(build(a, e, "saba"), CFG)
    return res["naff"], res["status"]


def one(par):
    return (megno(par),) + naff(par)


def main(ncpu=6):
    parameters = [(a, e) for e in PAR_E for a in PAR_A]
    with Pool(ncpu) as pool:
        out = pool.map(one, parameters, chunksize=40)
    meg = np.array([o[0] for o in out]).reshape(NGRID, NGRID)
    nf = np.array([o[1] for o in out], dtype=float).reshape(NGRID, NGRID)
    status = np.array([o[2] for o in out]).reshape(NGRID, NGRID)
    np.savez("megno_comparison.npz", a=PAR_A, e=PAR_E, megno=meg, naff=nf,
             status=status)

    import matplotlib.pyplot as plt
    extent = [PAR_A.min(), PAR_A.max(), PAR_E.min(), PAR_E.max()]
    kw = dict(interpolation="none", cmap="RdYlGn_r", origin="lower",
              aspect="auto", extent=extent)
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    im = axs[0].imshow(meg, vmin=1.9, vmax=4, **kw)
    fig.colorbar(im, ax=axs[0]).set_label(r"MEGNO $\langle Y \rangle$")
    axs[0].set_title("MEGNO, 500 yr (REBOUND example)")
    im = axs[1].imshow(np.where(status == "integration_failed", 0.0, nf),
                       vmin=-8, vmax=0, **kw)
    fig.colorbar(im, ax=axs[1]).set_label(
        r"NAFF $=\max_j \log_{10}|n_{j,2}-n_{j,1}|/n_{j,0}$")
    axs[1].set_title("mean-longitude NAFF, 2 x 25 kyr, SABA(10,6,4)")
    for ax in axs:
        ax.set_xlabel("semi-major axis $a$")
        ax.set_ylabel("eccentricity $e$")
    fig.tight_layout()
    fig.savefig("megno_comparison.png", dpi=150)
    print(f"escapes: MEGNO (500 yr) {(meg == 10.).sum()}, NAFF (50 kyr) "
          f"{(status == 'integration_failed').sum()}; naff_failed "
          f"{(status == 'naff_failed').sum()}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 6)
