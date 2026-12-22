"""Posterior-sweep driver: multiprocessing + per-sample atomic resume.

The caller supplies a factory ``make_sim(sample)`` that returns either:

* a ``rebound.Simulation``, or
* a 2-tuple ``(rebound.Simulation, metadata_dict)`` where ``metadata_dict``
  carries per-sample scalars (e.g. ``imut_sample``, ``e_b``) the caller wants
  saved alongside the NAFF output for later filtering.

The factory is called exactly once per sample on the worker process. It must
be picklable (defined at module level) if you use ``spawn``-based pools.
``fork`` (Linux default) tolerates closures but is incompatible with some
threaded libraries -- see README for the OMP/MKL caveat.
"""
import glob
import os
import time
from typing import Any, Callable, Optional, Sequence

import numpy as np

from .core import NaffConfig, naff_stability


# Set once by _init_worker via Pool(initializer=...); never module-level globals.
_MAKE_SIM: Optional[Callable[[Any], Any]] = None
_CFG: Optional[NaffConfig] = None
_OUTDIR: Optional[str] = None


def _init_worker(make_sim_fn, cfg, outdir):
    global _MAKE_SIM, _CFG, _OUTDIR
    _MAKE_SIM = make_sim_fn
    _CFG = cfg
    _OUTDIR = outdir


def _unpack(rv):
    if isinstance(rv, tuple) and len(rv) == 2:
        return rv[0], (rv[1] or {})
    return rv, {}


def _flatten_for_npz(res: dict) -> dict:
    """Flatten the nested 'initial' / 'meta' dicts into npz-friendly arrays."""
    flat = {}
    for k, v in res.items():
        if k in ("initial", "meta"):
            continue
        if isinstance(v, dict):
            continue
        flat[k] = v
    for k, v in res.get("initial", {}).items():
        flat[f"init_{k}"] = np.asarray(v)
    for k, v in res.get("meta", {}).items():
        flat[f"meta_{k}"] = np.asarray(v)
    for k in ("naff_per_planet", "n0", "n1", "n2"):
        if k in flat:
            flat[k] = np.asarray(flat[k], dtype=float)
    return flat


def _worker(task):
    i, sample = task
    outfile = os.path.join(_OUTDIR, f"{i:06d}.npz")
    if os.path.exists(outfile):
        return i, None
    try:
        sim, meta = _unpack(_MAKE_SIM(sample))
        res = naff_stability(sim, _CFG)
        res["meta"] = meta
    except Exception as e:
        res = {"naff": np.nan, "stable": False, "status": "error",
               "error": str(e), "initial": {}, "meta": {}}
    tmp = outfile + ".tmp"
    np.savez(tmp, **_flatten_for_npz(res))
    os.replace(tmp + ".npz", outfile)
    return i, float(res["naff"])


def run_sweep(samples: Sequence[Any],
              make_sim: Callable[[Any], Any],
              cfg: NaffConfig = NaffConfig(),
              outdir: str = "naff_out",
              ncpu: int = 1,
              progress_every: int = 200,
              start_method: str = "fork") -> dict:
    """Run the NAFF chaos indicator on a list of posterior samples.

    Parameters
    ----------
    samples : sequence
        Passed verbatim to ``make_sim``, one per index.
    make_sim : callable
        ``make_sim(sample) -> Simulation`` or ``(Simulation, metadata_dict)``.
    cfg : NaffConfig
    outdir : str
        Per-sample results are written atomically to ``{outdir}/{i:06d}.npz``.
        Re-running the same call skips finished samples (free resume).
    ncpu : int
        Workers for the multiprocessing pool. 1 runs serially.
    start_method : str
        Pool start method ("fork" default; use "spawn" on Mac/Windows or when
        combining with threaded libraries that dislike fork).
    """
    os.makedirs(outdir, exist_ok=True)
    N = len(samples)
    tasks = list(enumerate(samples))
    t0 = time.time()

    if ncpu <= 1:
        _init_worker(make_sim, cfg, outdir)
        for task in tasks:
            _worker(task)
    else:
        from multiprocessing import get_context
        ctx = get_context(start_method)
        with ctx.Pool(ncpu,
                      initializer=_init_worker,
                      initargs=(make_sim, cfg, outdir)) as pool:
            done = 0
            for i, val in pool.imap_unordered(_worker, tasks, chunksize=1):
                done += 1
                if done % progress_every == 0 or done <= 5:
                    v = val if val is not None else float("nan")
                    print(f"  [{done}/{N}] NAFF={v:.2f} "
                          f"({time.time() - t0:.0f}s)", flush=True)

    print(f"[run_sweep] done in {time.time() - t0:.0f}s")
    return aggregate(outdir, cfg.log10_threshold)


def aggregate(outdir: str,
              log10_threshold: float = -6.0,
              aggfile: Optional[str] = None) -> dict:
    """Collect every per-sample npz into one in-memory dict (and one npz).

    Keys present in the first file determine the collected set; keys missing
    from later files are filled with NaN (float) or empty-array (object).
    """
    files = sorted(glob.glob(os.path.join(outdir, "*.npz")))
    if not files:
        return {"N_total": 0, "N_ok": 0, "N_stable": 0, "stable_frac": 0.0,
                "files": [], "threshold_log10": log10_threshold}

    with np.load(files[0]) as d0:
        keys = list(d0.files)

    cols = {k: [] for k in keys}
    for fp in files:
        with np.load(fp) as d:
            for k in keys:
                if k in d.files:
                    cols[k].append(d[k])
                else:
                    cols[k].append(None)

    stacked = {}
    for k, vs in cols.items():
        try:
            vs_clean = [v if v is not None else np.nan for v in vs]
            stacked[k] = np.array(vs_clean)
        except Exception:
            stacked[k] = np.array(vs, dtype=object)

    naff = np.asarray(stacked.get("naff", np.array([])), dtype=float)
    status = stacked.get("status", np.array([], dtype=str)).astype(str)
    ok = status == "ok"
    stable = ok & (naff < log10_threshold)
    # stable_frac is over the samples with a determined NAFF value
    # (status "ok" or "integration_failed"); "naff_failed"/"error" are excluded.
    determined = ok | (status == "integration_failed")

    summary = {
        "N_total": int(naff.size),
        "N_ok": int(ok.sum()),
        "N_integration_failed": int((status == "integration_failed").sum()),
        "N_undetermined": int((~determined).sum()),
        "N_stable": int(stable.sum()),
        "stable_frac": float(stable.sum() / determined.sum()) if determined.any() else 0.0,
        "stable_mask": stable,
        "files": files,
        "threshold_log10": log10_threshold,
        **stacked,
    }

    if aggfile is not None:
        to_save = {k: v for k, v in summary.items()
                   if isinstance(v, np.ndarray) and v.dtype != object}
        to_save["threshold_log10"] = log10_threshold
        np.savez(aggfile, **to_save)

    return summary
