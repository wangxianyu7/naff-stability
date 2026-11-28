# naff-stability

Frequency-analysis chaos indicator (Laskar 1993 / Correia-style) for N-body
posteriors. Builds REBOUND simulations from orbital-element samples,
integrates with symplectic SABA (+ optional 1PN GR via REBOUNDx), extracts
dominant frequencies of the Poincare variables

* `z_k = e_k exp(i varpi_k)`
* `xi_k = sin(i_k/2) exp(i Omega_k)`

via PyNAFF in two consecutive windows of equal length, and reports

```
D = |f1 - f2| / <|f1 + f2|/2>
```

for every planet and variable. `log10 max(D) < -6` is conventionally stable.

## Install

```bash
pip install -e .
```

Requires REBOUND >= 4, REBOUNDx >= 4, PyNAFF. Python >= 3.9.

## Quick start

```python
from naff_stability import StabilityConfig, PlanetIC, SystemIC, naff_stability_one

MJUP = 9.5459e-4
cfg = StabilityConfig()   # saba type=10,6,4, 25 kyr window, 1500 pts, log10D<-6, 1PN GR

ic = SystemIC(
    Mstar=1.0,
    planets=[
        PlanetIC(m=1.0 * MJUP, P=10.0, e=0.10, inc=0.02, omega=1.5, M=0.5),
        PlanetIC(m=0.6 * MJUP, P=25.0, e=0.25, inc=0.05, Omega=0.3, omega=0.8, M=2.0),
    ],
)

res = naff_stability_one(ic, cfg)
print(f"D_max={res['D_max']:.2e}  stable={res['stable']}")
```

## Posterior sweep with multiprocessing resume

```python
from naff_stability import run_sweep

systems = [ ... ]   # list of SystemIC built from your posterior
summary = run_sweep(systems, cfg, outdir="my_naff_out/", ncpu=60)
print(f"stable: {summary['N_stable']}/{summary['N_total']} "
      f"({summary['stable_frac']*100:.1f}%)")
```

`run_sweep` writes one atomic `{i:06d}.npz` per sample, so re-running the
same call skips finished ones (resume after a SLURM timeout is free).

## Transit-timed posteriors

If your posterior stores transit epochs rather than mean anomaly at t=0, use
the helper:

```python
from naff_stability.core import mean_anomaly_at_ref
M = mean_anomaly_at_ref(P, e, omega, t_transit)
```


## Configuration

`StabilityConfig` fields (defaults match Masuda/jnkepler usage):

| field | default | meaning |
|---|---|---|
| `integrator` | `"saba"` | rebound integrator |
| `saba_type` | `"10,6,4"` | SABA order (Blanes+2013) |
| `dt` | `None` | explicit timestep; else `P_inner / dt_frac` |
| `dt_frac` | `25.0` | fallback dt divisor |
| `use_gr` | `True` | add REBOUNDx 1PN `gr_potential` |
| `gr_c` | `173.144632674` | c in AU/day |
| `window_yr` | `25000.0` | length of each NAFF window |
| `n_pts` | `1500` | samples per window |
| `naff_nterms` | `1` | number of NAFF terms to extract |
| `log10_D_threshold` | `-6.0` | stable if `log10 D_max` below this |

## References

* Laskar 1993, Physica D 67, 257 (NAFF).
* Blanes, Casas, Farres, Laskar, Makazaga, Murua 2013, Appl. Numer. Math. 68, 58 (SABA(p,q,r)).
* Rein & Tamayo 2019, MNRAS 485, 5490 (REBOUND SABA).
* Correia, Laskar, de Surgy 2003, Icarus 163, 1.
