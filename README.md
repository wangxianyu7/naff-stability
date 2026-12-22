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

* Laskar 1993, Physica D 67, 257 (NAFF).
* Blanes, Casas, Farres, Laskar, Makazaga, Murua 2013, Appl. Numer. Math. 68, 58 (SABA(p,q,r)).
* Rein & Tamayo 2019, MNRAS 485, 5490 (REBOUND SABA).
* Correia, Laskar, de Surgy 2003, Icarus 163, 1.
* Stalport et al. 2022, A&A 664, A53 (mean-longitude NAFF indicator).
