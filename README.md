# naff-stability

Frequency-analysis chaos indicator (Laskar 1993) for N-body posteriors, in the
mean-longitude form of Stalport et al. 2022 (A&A 664, A53, Eq. 1).

You build a `rebound.Simulation` the normal way -- `sim.add(m=..., P=..., e=..., ...)`,
pick a timestep, attach REBOUNDx forces (GR, tides, ...) if you want them.
The integrator must be SABA(10,6,4) (`sim.integrator = "saba"`,
`sim.ri_saba.type = "10,6,4"`); anything else raises a ValueError.
`naff_stability` then integrates the sim forward through
two consecutive windows, measures each planet's mean motion with NAFF on its
mean longitude in each window, and reports

```
NAFF = max_j log10( |n_j,2 - n_j,1| / n_j,0 )
```

with `n_j,0` the initial Keplerian mean motion. The signal is
`exp(i (lambda_j - n_j,0 t))`, so NAFF sees only the slow offset and the coarse
output sampling does not alias the orbital frequency. Half 2's line is the one
of its strongest `n_terms_match` lines closest to half 1's main line, which
avoids a peak-swap artifact when two lines have nearly equal amplitude.

Regular orbits give NAFF of about -8 to -9; strongly chaotic ones about -2 to -3.
`NAFF < -6` is the default threshold, but calibrate it on known-regular initial
conditions of your own system.

Why not the secular variables `z = e exp(i varpi)`, `xi = sin(i/2) exp(i Omega)`
(used before v0.4): for regular orbits their two-window frequency drift has no
plateau in window length (it falls roughly as W^-2.8), so a fixed threshold on it
is not meaningful.

## MEGNO + WHFast vs NAFF + SABA(10,6,4)

![MEGNO + WHFast vs NAFF + SABA(10,6,4)](docs/megno_comparison.png)

Left: the REBOUND MEGNO stability-map example
(https://rebound.hanno-rein.de/ipython_examples/Megno/), one to one. A Saturn-like
planet's (a, e) is scanned on an 80 x 80 grid next to a Jupiter-like planet, with
WHFast for 500 yr. Right: NAFF on the same initial conditions, with SABA(10,6,4)
over 2 x 25 kyr. NAFF needs each window to span several secular periods, so it
uses a much longer integration than MEGNO. Over that time about 3000 grid points
escape (about 700 in 500 yr), and the regular region is resolved from about -4 to -8.
On this grid SABA(10,6,4) NAFF agrees with IAS15 to better than 0.01 dex wherever
NAFF < -4. Reproduce with `examples/megno_comparison.py`.

## Install

```bash
pip install -e .
```

Requires REBOUND >= 4, REBOUNDx >= 4, PyNAFF, numpy. Python >= 3.9.

## Quick start

```python
import rebound, reboundx
from naff_stability import NaffConfig, naff_stability

MJUP = 9.5459e-4

sim = rebound.Simulation()
sim.units = ("day", "AU", "Msun")
sim.add(m=1.0)                                             # star
sim.add(m=1.0 * MJUP, P=10.0, e=0.10, inc=0.02, omega=1.5) # inner
sim.add(m=0.6 * MJUP, P=25.0, e=0.25, inc=0.05, Omega=0.3) # outer
sim.integrator = "saba"
sim.ri_saba.type = "10,6,4"
sim.dt = sim.particles[1].P / 25
sim.move_to_com()

# optional 1PN GR
rebx = reboundx.Extras(sim)
gr = rebx.load_force("gr_potential")
gr.params["c"] = 173.144632674
rebx.add_force(gr)

res = naff_stability(sim, NaffConfig())
print(f"NAFF={res['naff']:.2f}  status={res['status']}  stable={res['stable']}")
```

Everything else about the physics -- timestep, GR, tides, collisions,
units, number of planets, mass ratios -- lives in the sim object you built.
`naff_stability` is just the frequency-analysis layer.

## Posterior sweep with multiprocessing resume

Write a module-level factory `make_sim(sample) -> rebound.Simulation` (or
`(Simulation, metadata_dict)`) and hand it to `run_sweep`:

```python
from naff_stability import NaffConfig, run_sweep

def make_sim(sample):
    sim = rebound.Simulation()
    sim.add(m=sample["Mstar"])
    sim.add(m=sample["m1"], P=sample["P1"], e=sample["e1"], ...)
    sim.add(m=sample["m2"], P=sample["P2"], e=sample["e2"], ...)
    sim.integrator = "saba"; sim.ri_saba.type = "10,6,4"
    sim.dt = sample["P1"] / 25; sim.move_to_com()
    # per-sample columns to keep for downstream filtering:
    meta = {"imut": sample["imut"], "e1": sample["e1"], "e2": sample["e2"]}
    return sim, meta

summary = run_sweep(samples=my_list_of_dicts,
                    make_sim=make_sim,
                    cfg=NaffConfig(),
                    outdir="out/",
                    ncpu=60)
print(f"stable: {summary['N_stable']}/{summary['N_total']} "
      f"({summary['stable_frac']*100:.1f}%)")
# metadata comes back collected across all samples:
print(summary["meta_imut"][summary["stable_mask"]])
```

`run_sweep` writes one atomic `{i:06d}.npz` per sample, so a second run of
the same call skips finished ones (free SLURM-timeout resume). The returned
summary dict collects every stored column across all samples, including:

* `naff`, `status`, `stable_mask`
* `naff_per_planet`, `n0`, `n1`, `n2` (shape `[N_samples, N_planets]`; mean motions in rad per sim time unit)
* counts `N_ok`, `N_integration_failed` (the integrator raised: treated as unstable)
  and `N_undetermined` (PyNAFF found no line, or the factory raised: excluded from `stable_frac`)
* `init_e`, `init_inc_deg`, `init_Omega_deg`, `init_mutual_inc_deg_1_2`, ...
* `meta_<key>` for anything your factory put in `metadata_dict`

### Thread caveat

If you use `fork` (the default on Linux and the usual choice on HPC) with
MKL/OpenMP-threaded NumPy, pin threads in the sbatch to avoid deadlocks:

```bash
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
```

On macOS/Windows pass `start_method="spawn"` to `run_sweep` (requires
`make_sim` to be module-level / picklable).

## Transit-timed posteriors

If your posterior stores transit epochs rather than mean anomaly at t=0, use
the helper:

```python
from naff_stability import mean_anomaly_at_ref
M = mean_anomaly_at_ref(P, e, omega, t_transit)
```


## Examples

* `examples/validate.py`: three reference systems (regular, near-2:1 chaotic, packed).
* `examples/validate_standardmap.py`: the NAFF layer alone, on the Chirikov standard map.
* `examples/megno_comparison.py`: the REBOUND MEGNO stability-map example
  (https://rebound.hanno-rein.de/ipython_examples/Megno/) reproduced one to one,
  next to NAFF (2 x 25 kyr) on the same 80 x 80 grid.

## Configuration

`NaffConfig` fields:

| field | default | meaning |
|---|---|---|
| `window_yr` | `25000.0` | length of EACH of the two windows (yr); total integration is twice this |
| `dt_sample_yr` | `1.5625` | output sampling (yr); Stalport+2022's (20000 outputs over 31.25 kyr) |
| `n_terms_match` | `5` | half-2 lines searched for the one matching half 1's main line |
| `log10_threshold` | `-6.0` | stable if `naff` below this |
| `yr_in_sim_units` | `None` | override auto-detect from `sim.units` (day/yr/s) |

Everything else (dt, GR, tides) is set on the sim itself, so
there is nothing to pass through this package.

## References

* Laskar 1993, Physica D 67, 257 (frequency analysis, NAFF).

  <details><summary>BibTeX</summary>

  ```bibtex
  @ARTICLE{1993PhyD...67..257L,
         author = {{Laskar}, Jacques},
          title = "{Frequency analysis for multi-dimensional systems. Global dynamics and diffusion}",
        journal = {Physica D Nonlinear Phenomena},
           year = 1993,
          month = aug,
         volume = {67},
         number = {1-3},
          pages = {257-281},
            doi = {10.1016/0167-2789(93)90210-R},
         adsurl = {https://scixplorer.org/abs/1993PhyD...67..257L},
        adsnote = {Provided by the SAO/NASA Astrophysics Data System}
  }
  ```

  </details>

* Correia et al. 2005, A&A 440, 751 (frequency analysis applied to an exoplanet system, HD 202206).

  <details><summary>BibTeX</summary>

  ```bibtex
  @ARTICLE{2005A&A...440..751C,
         author = {{Correia}, A.~C.~M. and {Udry}, S. and {Mayor}, M. and {Laskar}, J. and {Naef}, D. and {Pepe}, F. and {Queloz}, D. and {Santos}, N.~C.},
          title = "{The CORALIE survey for southern extra-solar planets. XIII. A pair of planets around HD{\,}202206 or a circumbinary planet?}",
        journal = {\aap},
       keywords = {techniques: radial velocities, techniques: spectroscopic, stars: individual: HD 202206, stars: binaries: general, stars: planetary systems, Astrophysics},
           year = 2005,
          month = sep,
         volume = {440},
         number = {2},
          pages = {751-758},
            doi = {10.1051/0004-6361:20042376},
  archivePrefix = {arXiv},
         eprint = {astro-ph/0411512},
   primaryClass = {astro-ph},
         adsurl = {https://scixplorer.org/abs/2005A&A...440..751C},
        adsnote = {Provided by the SAO/NASA Astrophysics Data System}
  }
  ```

  </details>

* Couetdic et al. 2010, A&A 519, A10 (NAFF stability indicator on mean motions, calibration).

  <details><summary>BibTeX</summary>

  ```bibtex
  @ARTICLE{2010A&A...519A..10C,
         author = {{Couetdic}, J. and {Laskar}, J. and {Correia}, A.~C.~M. and {Mayor}, M. and {Udry}, S.},
          title = "{Dynamical stability analysis of the HD 202206 system and constraints to the planetary orbits}",
        journal = {\aap},
       keywords = {stars: individual: HD 202206, planetary systems, methods: numerical, techniques: radial velocities, celestial mechanics, Astrophysics - Earth and Planetary Astrophysics},
           year = 2010,
          month = sep,
         volume = {519},
            eid = {A10},
          pages = {A10},
            doi = {10.1051/0004-6361/200913635},
  archivePrefix = {arXiv},
         eprint = {0911.1963},
   primaryClass = {astro-ph.EP},
         adsurl = {https://scixplorer.org/abs/2010A&A...519A..10C},
        adsnote = {Provided by the SAO/NASA Astrophysics Data System}
  }
  ```

  </details>

* Stalport et al. 2022, A&A 664, A53 (the mean-longitude NAFF indicator used here, Eq. 1).

  <details><summary>BibTeX</summary>

  ```bibtex
  @ARTICLE{2022A&A...664A..53S,
         author = {{Stalport}, M. and {Delisle}, J.-B. and {Udry}, S. and {Matthews}, E.~C. and {Bourrier}, V. and {Leleu}, A.},
          title = "{A general stability-driven approach for the refinement of multi-planet systems}",
        journal = {\aap},
       keywords = {planets and satellites: dynamical evolution and stability, methods: numerical, techniques: radial velocities, celestial mechanics, Astrophysics - Earth and Planetary Astrophysics, Physics - Computational Physics},
           year = 2022,
          month = aug,
         volume = {664},
            eid = {A53},
          pages = {A53},
            doi = {10.1051/0004-6361/202142809},
  archivePrefix = {arXiv},
         eprint = {2205.09319},
   primaryClass = {astro-ph.EP},
         adsurl = {https://scixplorer.org/abs/2022A&A...664A..53S},
        adsnote = {Provided by the SAO/NASA Astrophysics Data System}
  }
  ```

  </details>

* Blanes et al. 2013, Appl. Numer. Math. 68, 58 (SABA(10,6,4)); ADS has the arXiv version below.

  <details><summary>BibTeX</summary>

  ```bibtex
  @ARTICLE{2012arXiv1208.0689B,
         author = {{Blanes}, Sergio and {Casas}, Fernando and {Farres}, Ariadna and {Laskar}, Jacques and {Makazaga}, Joseba and {Murua}, Ander},
          title = "{New families of symplectic splitting methods for numerical integration in dynamical astronomy}",
        journal = {arXiv e-prints},
       keywords = {Numerical Analysis, Earth and Planetary Astrophysics, Computational Physics},
           year = 2012,
          month = aug,
            eid = {arXiv:1208.0689},
          pages = {arXiv:1208.0689},
            doi = {10.48550/arXiv.1208.0689},
  archivePrefix = {arXiv},
         eprint = {1208.0689},
   primaryClass = {cs.NA},
         adsurl = {https://scixplorer.org/abs/2012arXiv1208.0689B},
        adsnote = {Provided by the SAO/NASA Astrophysics Data System}
  }
  ```

  </details>

* Rein, Tamayo & Brown 2019, MNRAS 489, 4632 (SABA in REBOUND).

  <details><summary>BibTeX</summary>

  ```bibtex
  @ARTICLE{2019MNRAS.489.4632R,
         author = {{Rein}, Hanno and {Tamayo}, Daniel and {Brown}, Garett},
          title = "{High-order symplectic integrators for planetary dynamics and their implementation in REBOUND}",
        journal = {\mnras},
       keywords = {gravitation, methods: numerical, planets and satellites: dynamical evolution and stability, Astrophysics - Earth and Planetary Astrophysics, Astrophysics - Instrumentation and Methods for Astrophysics, Physics - Computational Physics},
           year = 2019,
          month = nov,
         volume = {489},
         number = {4},
          pages = {4632-4640},
            doi = {10.1093/mnras/stz2503},
  archivePrefix = {arXiv},
         eprint = {1907.11335},
   primaryClass = {astro-ph.EP},
         adsurl = {https://scixplorer.org/abs/2019MNRAS.489.4632R},
        adsnote = {Provided by the SAO/NASA Astrophysics Data System}
  }
  ```

  </details>

* Rein & Liu 2012, A&A 537, A128 (REBOUND).

  <details><summary>BibTeX</summary>

  ```bibtex
  @ARTICLE{2012A&A...537A.128R,
         author = {{Rein}, H. and {Liu}, S.-F.},
          title = "{REBOUND: an open-source multi-purpose N-body code for collisional dynamics}",
        journal = {\aap},
       keywords = {methods: numerical, planets and satellites: rings, protoplanetary disks, Astrophysics - Earth and Planetary Astrophysics, Astrophysics - Instrumentation and Methods for Astrophysics, Mathematics - Dynamical Systems, Physics - Computational Physics},
           year = 2012,
          month = jan,
         volume = {537},
            eid = {A128},
          pages = {A128},
            doi = {10.1051/0004-6361/201118085},
  archivePrefix = {arXiv},
         eprint = {1110.4876},
   primaryClass = {astro-ph.EP},
         adsurl = {https://scixplorer.org/abs/2012A&A...537A.128R},
        adsnote = {Provided by the SAO/NASA Astrophysics Data System}
  }
  ```

  </details>

* Rein & Tamayo 2015, MNRAS 452, 376 (WHFast).

  <details><summary>BibTeX</summary>

  ```bibtex
  @ARTICLE{2015MNRAS.452..376R,
         author = {{Rein}, Hanno and {Tamayo}, Daniel},
          title = "{WHFAST: a fast and unbiased implementation of a symplectic Wisdom-Holman integrator for long-term gravitational simulations}",
        journal = {\mnras},
       keywords = {gravitation, methods: numerical, planets and satellites: dynamical evolution and stability, Earth and Planetary Astrophysics, Instrumentation and Methods for Astrophysics, Numerical Analysis, Chaotic Dynamics, Computational Physics},
           year = 2015,
          month = sep,
         volume = {452},
         number = {1},
          pages = {376-388},
            doi = {10.1093/mnras/stv1257},
  archivePrefix = {arXiv},
         eprint = {1506.01084},
   primaryClass = {astro-ph.EP},
         adsurl = {https://scixplorer.org/abs/2015MNRAS.452..376R},
        adsnote = {Provided by the SAO/NASA Astrophysics Data System}
  }
  ```

  </details>

* Cincotta & Simo 2000, A&AS 147, 205 (MEGNO).

  <details><summary>BibTeX</summary>

  ```bibtex
  @ARTICLE{2000A&AS..147..205C,
         author = {{Cincotta}, P.~M. and {Sim{\'o}}, C.},
          title = "{Simple tools to study global dynamics in non-axisymmetric galactic potentials - I}",
        journal = {\aaps},
       keywords = {GALAXIES: DYNAMICS, STELLAR DYNAMICS, METHODS: ANALYTICAL-NUMERICAL, CHAOS},
           year = 2000,
          month = dec,
         volume = {147},
          pages = {205-228},
            doi = {10.1051/aas:2000108},
         adsurl = {https://scixplorer.org/abs/2000A&AS..147..205C},
        adsnote = {Provided by the SAO/NASA Astrophysics Data System}
  }
  ```

  </details>
