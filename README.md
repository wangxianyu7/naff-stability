# naff-stability

Frequency-analysis chaos indicator (Laskar 1993) for N-body posteriors.

You build a `rebound.Simulation` the normal way -- `sim.add(m=..., P=..., e=..., ...)`,
pick an integrator and timestep, attach REBOUNDx forces (GR, tides, ...)
if you want them. `naff_stability` then integrates the sim forward through
two consecutive windows, extracts the dominant NAFF frequency of the
Poincare variables

* `z_k = e_k exp(i varpi_k)`
* `xi_k = sin(i_k / 2) exp(i Omega_k)`

in each window, and reports

```
D = |f1 - f2| / <|f1 + f2| / 2>
```

for every planet and variable. `log10 max(D) < -6` is conventionally stable.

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
print(f"D_max={res['D_max']:.2e}  stable={res['stable']}")
```

Everything about the physics -- integrator, timestep, GR, tides, collisions,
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

* `D_max`, `stable_mask`
* `f_z1`, `f_z2`, `f_xi1`, `f_xi2` (shape `[N_samples, N_planets]`)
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


## Configuration

`NaffConfig` fields (defaults match Masuda / jnkepler usage):

| field | default | meaning |
|---|---|---|
| `window_yr` | `25000.0` | length of each NAFF window (yr) |
| `n_pts` | `1500` | samples per window |
| `naff_nterms` | `1` | number of NAFF terms to extract |
| `log10_D_threshold` | `-6.0` | stable if `log10 D_max` below this |
| `yr_in_sim_units` | `None` | override auto-detect from `sim.units[0]` (day/yr/s) |

Everything else (SABA order, dt, GR, tides) is set on the sim itself, so
there is nothing to pass through this package.

## References

* Laskar 1993, Physica D 67, 257 (NAFF).
* Blanes, Casas, Farres, Laskar, Makazaga, Murua 2013, Appl. Numer. Math. 68, 58 (SABA(p,q,r)).
* Rein & Tamayo 2019, MNRAS 485, 5490 (REBOUND SABA).
* Correia, Laskar, de Surgy 2003, Icarus 163, 1.
