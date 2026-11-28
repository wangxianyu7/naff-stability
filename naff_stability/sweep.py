"""Posterior-sweep driver: multiprocessing + per-sample atomic resume."""
import glob
import os
import time
from typing import List, Optional

import numpy as np

from .core import SystemIC, StabilityConfig, naff_stability_one


def _flatten_for_npz(res: dict) -> dict:
    """Flatten the nested 'initial' dict into npz-friendly arrays."""
    flat = {k: v for k, v in res.items()
            if k not in ("initial",) and not isinstance(v, dict)}
    init = res.get("initial", {})
    for k, v in init.items():
        flat[f"init_{k}"] = np.asarray(v)
    for k in ("f_z1", "f_z2", "f_xi1", "f_xi2"):
        if k in flat:
            flat[k] = np.asarray(flat[k], dtype=float)
    return flat


def _worker(task):
    i, ic, cfg, outdir = task
    outfile = os.path.join(outdir, f"{i:06d}.npz")
    if os.path.exists(outfile):
        return i, None
    try:
        res = naff_stability_one(ic, cfg)
    except Exception as e:
        res = {"D_max": np.inf, "stable": False, "error": str(e), "initial": {}}
    tmp = outfile + ".tmp"
    np.savez(tmp, **_flatten_for_npz(res))
    os.replace(tmp + ".npz", outfile)
    return i, float(res["D_max"])


def run_sweep(systems: List[SystemIC],
              cfg: StabilityConfig,
              outdir: str,
              ncpu: int = 1,
              progress_every: int = 200) -> dict:
    """Run the NAFF stability test on a list of SystemIC objects.

    Per-sample results are written atomically to ``{outdir}/{i:06d}.npz``.
    Re-running the same call skips already-finished samples (resume).
    """
    os.makedirs(outdir, exist_ok=True)
    N = len(systems)
    tasks = [(i, systems[i], cfg, outdir) for i in range(N)]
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
                    log = np.log10(Dm_disp + 1e-30) if np.isfinite(Dm_disp) else np.nan
                    print(f"  [{done}/{N}] logD={log:.2f} "
                          f"({time.time() - t0:.0f}s)", flush=True)

    print(f"[run_sweep] done in {time.time() - t0:.0f}s")
    return aggregate(outdir, cfg.log10_D_threshold)


def aggregate(outdir: str, log10_D_threshold: float = -6.0,
              aggfile: Optional[str] = None) -> dict:
    """Aggregate per-sample npz into one dict (and optionally one npz file)."""
    files = sorted(glob.glob(os.path.join(outdir, "*.npz")))
    Ds = np.array([float(np.load(fp)["D_max"]) for fp in files]) if files else np.array([])
    stable = np.log10(Ds + 1e-30) < log10_D_threshold if Ds.size else np.array([], dtype=bool)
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
