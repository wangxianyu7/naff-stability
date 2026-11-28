"""Posterior-sweep driver: multiprocessing + per-sample atomic resume.

The caller supplies a factory ``make_sim(sample)`` that returns a fresh
``rebound.Simulation`` for a single posterior sample. The factory is where
all rebound/REBOUNDx setup lives (particles, integrator, dt, GR, tides, ...),
and it is called exactly once per sample on the worker process.
"""
import glob
import os
import time
from typing import Any, Callable, List, Optional, Sequence

import numpy as np

from .core import NaffConfig, naff_stability


def _flatten_for_npz(res: dict) -> dict:
    """Flatten the nested 'initial' dict into npz-friendly arrays."""
    flat = {k: v for k, v in res.items()
            if k != "initial" and not isinstance(v, dict)}
    for k, v in res.get("initial", {}).items():
        flat[f"init_{k}"] = np.asarray(v)
    for k in ("f_z1", "f_z2", "f_xi1", "f_xi2"):
        if k in flat:
            flat[k] = np.asarray(flat[k], dtype=float)
    return flat


# Module-level globals so fork-pool workers can see the factory + cfg without
# pickling them per task. Populated by run_sweep().
_WORKER_MAKE_SIM: Optional[Callable[[Any], Any]] = None
_WORKER_CFG: Optional[NaffConfig] = None
_WORKER_OUTDIR: Optional[str] = None


def _worker(task):
    i, sample = task
    outfile = os.path.join(_WORKER_OUTDIR, f"{i:06d}.npz")
    if os.path.exists(outfile):
        return i, None
    try:
        sim = _WORKER_MAKE_SIM(sample)
        res = naff_stability(sim, _WORKER_CFG)
    except Exception as e:
        res = {"D_max": np.inf, "stable": False, "error": str(e), "initial": {}}
    tmp = outfile + ".tmp"
    np.savez(tmp, **_flatten_for_npz(res))
    os.replace(tmp + ".npz", outfile)
    return i, float(res["D_max"])


def run_sweep(samples: Sequence[Any],
              make_sim: Callable[[Any], Any],
              cfg: NaffConfig = NaffConfig(),
              outdir: str = "naff_out",
              ncpu: int = 1,
              progress_every: int = 200) -> dict:
    """Run the NAFF chaos indicator on a list of posterior samples.

    Parameters
    ----------
    samples : sequence
        One entry per posterior sample. Each is passed verbatim to ``make_sim``.
    make_sim : callable
        ``make_sim(sample) -> rebound.Simulation``. Must be importable in the
        worker process (defined at module level, not a closure) when ncpu > 1.
    cfg : NaffConfig
    outdir : str
        Per-sample results are written atomically to ``{outdir}/{i:06d}.npz``.
        Re-running the same call skips finished samples (free resume).
    ncpu : int
        Workers for the fork-based multiprocessing pool. 1 runs serially.
    """
    global _WORKER_MAKE_SIM, _WORKER_CFG, _WORKER_OUTDIR
    os.makedirs(outdir, exist_ok=True)
    _WORKER_MAKE_SIM = make_sim
    _WORKER_CFG = cfg
    _WORKER_OUTDIR = outdir

    N = len(samples)
    tasks = list(enumerate(samples))
    t0 = time.time()

    if ncpu <= 1:
        for task in tasks:
            _worker(task)
    else:
        from multiprocessing import get_context
        ctx = get_context("fork")
        with ctx.Pool(ncpu) as pool:
            done = 0
            for i, Dm in pool.imap_unordered(_worker, tasks, chunksize=1):
                done += 1
                if done % progress_every == 0 or done <= 5:
                    Dm_disp = Dm if Dm is not None else float("nan")
                    log = (np.log10(Dm_disp + 1e-30)
                           if np.isfinite(Dm_disp) else np.nan)
                    print(f"  [{done}/{N}] logD={log:.2f} "
                          f"({time.time() - t0:.0f}s)", flush=True)

    print(f"[run_sweep] done in {time.time() - t0:.0f}s")
    return aggregate(outdir, cfg.log10_D_threshold)


def aggregate(outdir: str,
              log10_D_threshold: float = -6.0,
              aggfile: Optional[str] = None) -> dict:
    """Aggregate per-sample npz into one summary dict (and optionally one npz)."""
    files = sorted(glob.glob(os.path.join(outdir, "*.npz")))
    Ds = (np.array([float(np.load(fp)["D_max"]) for fp in files])
          if files else np.array([]))
    stable = (np.log10(Ds + 1e-30) < log10_D_threshold
              if Ds.size else np.array([], dtype=bool))
    summary = {
        "N_total": int(Ds.size),
        "N_stable": int(stable.sum()),
        "stable_frac": float(stable.sum() / Ds.size) if Ds.size else 0.0,
        "D_max": Ds,
        "stable_mask": stable,
        "files": files,
        "threshold_log10D": log10_D_threshold,
    }
    if aggfile is not None:
        np.savez(aggfile, D_max=Ds, stable_mask=stable,
                 threshold_log10D=log10_D_threshold)
    return summary
