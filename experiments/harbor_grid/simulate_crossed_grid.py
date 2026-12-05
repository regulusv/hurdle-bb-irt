"""Pre-spend check for the post-course crossed grid (Table 3, row 2; Appendix E).

Simulates fully crossed designs from Hurdle-BB-IRT at the real-data scales
fitted on the Phase 1 2-core (the Gate 2C plasmode scales), refits the model
on each simulated grid, and pools the true and recovered harness effects
eta_h over all grids (one grid has too few harness effects for a per-grid r).

Two analysis variants per design:
  eb       - the paper's default: empirical-Bayes scale for every group.
  fixed_eta - harness effects get a fixed weak prior (sigma_eta = 1.0, no EB),
              which treats them close to fixed effects in a crossed design.

  .venv/bin/python experiments/harbor_grid/simulate_crossed_grid.py [--seeds 200] [--workers N]

Writes outputs/phase5_presim/crossed_grid_eta_recovery.json. CPU only, $0.
Both designs spend the same 2,700 trials (models x harnesses x tasks x 5).
A fit that returns non-finite estimates counts as a failed grid.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT = ROOT / "outputs" / "phase5_presim"
K_TRIALS = 5
# (models, harnesses, tasks). The first entry is the planned grid. Both use 2,700 trials.
DESIGNS = ((6, 3, 30), (6, 6, 15))
VARIANTS = ("eb", "fixed_eta")
THRESHOLD = 0.92  # Gate 2C capability bar
BLOCKS = ("theta", "eta", "kappa", "zeta", "b")


def _pairs(n_models, n_harnesses):
    return [(f"m{j}", f"h{k}") for j in range(n_models) for k in range(n_harnesses)]


def _config(variant):
    from src.models.hurdle_bb_irt import STAGE1_GROUPS, STAGE2_GROUPS, HurdleConfig

    if variant == "eb":
        return HurdleConfig()
    groups = tuple(g for g in STAGE1_GROUPS + STAGE2_GROUPS if g != "eta")
    return HurdleConfig(eb_groups=groups)


def _one(args):
    (n_models, n_harnesses, n_tasks), variant, seed, scales = args
    import torch

    torch.set_num_threads(1)
    from src.models.hurdle_bb_irt import HurdleBetaBinomialIRT
    from src.models.synthetic import simulate_panel

    try:
        tr = simulate_panel(pairs=_pairs(n_models, n_harnesses), n_tasks=n_tasks, k_total=K_TRIALS,
                            seed=seed, **scales)
    except ValueError as e:  # generator draw outside its support: not a fit failure
        return {"seed": seed, "ok": False, "sim_error": repr(e)[:200]}
    t0 = time.time()
    out = {"seed": seed, "n_cells": len(tr.cells)}
    try:
        p = HurdleBetaBinomialIRT(_config(variant)).fit(tr.cells).get_params()
    except Exception as e:  # noqa: BLE001  (a crashed fit is a failed grid)
        out.update(ok=False, error=repr(e)[:200], fit_seconds=time.time() - t0)
        return out
    out["fit_seconds"] = time.time() - t0
    ok = True
    for k in BLOCKS:
        true = np.asarray(tr.params[k].reindex(p[k].index), float)
        est = np.asarray(p[k], float)
        ok &= bool(np.all(np.isfinite(true)) and np.all(np.isfinite(est)))
        out[k] = {"true": true.tolist(), "est": est.tolist()}
    out["sigma_eta_hat"] = float(p["sigma"]["eta"])
    out["ok"] = ok
    return out


def _summarize(rows, rng):
    sim_err = [r for r in rows if "sim_error" in r]
    rows = [r for r in rows if "sim_error" not in r]
    good = [r for r in rows if r["ok"]]
    res = {"n_grids": len(rows), "n_failed_fits": len(rows) - len(good), "n_sim_errors_skipped": len(sim_err)}
    if len(good) < 2:
        return res | {"pass": False}
    pooled = {}
    for k in BLOCKS:
        t_ = np.concatenate([r[k]["true"] for r in good])
        e_ = np.concatenate([r[k]["est"] for r in good])
        pooled[k] = {"pooled_r": float(np.corrcoef(t_, e_)[0, 1]),
                     "rmse": float(np.sqrt(np.mean((t_ - e_) ** 2))),
                     "sd_true": float(np.std(t_)), "n_points": int(t_.size)}
    boots = []
    for _ in range(2000):
        idx = rng.integers(0, len(good), len(good))
        t_ = np.concatenate([good[i]["eta"]["true"] for i in idx])
        e_ = np.concatenate([good[i]["eta"]["est"] for i in idx])
        boots.append(np.corrcoef(t_, e_)[0, 1])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    sig = np.array([r["sigma_eta_hat"] for r in good])
    # A failed fit counts against the design: it passes only if the pooled r
    # clears the bar and at most 5% of grids fail to fit.
    passed = bool(pooled["eta"]["pooled_r"] >= THRESHOLD and res["n_failed_fits"] <= 0.05 * len(rows))
    return res | {
        "pooled": pooled, "eta_pooled_r_ci95": [float(lo), float(hi)],
        "median_sigma_eta_hat": float(np.median(sig)),
        "frac_sigma_eta_at_floor": float(np.mean(sig <= 0.0301)),
        "median_fit_seconds": float(np.median([r["fit_seconds"] for r in good])),
        "pass": passed,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--workers", type=int, default=max(1, min(24, (os.cpu_count() or 2) // 2)))
    ap.add_argument("--designs", default="", help="e.g. 6x3x89,12x3x30 (default: the budget-matched pair)")
    ap.add_argument("--out", default="crossed_grid_eta_recovery.json")
    args = ap.parse_args(argv)
    designs = (tuple(tuple(int(x) for x in d.split("x")) for d in args.designs.split(","))
               if args.designs else DESIGNS)

    from src.models.run_phase2 import phase1_template, real_data_scales

    t0 = time.time()
    scales, _ = real_data_scales(phase1_template())
    print(f"[presim] real-data scales fitted in {time.time() - t0:.0f} s: "
          f"sigma_eta={scales['sd']['eta']:.3f} sigma_nu={scales['sd']['nu']:.3f}", flush=True)
    import multiprocessing as mp

    t1 = time.time()
    keys = [(d, v) for d in designs for v in VARIANTS]
    jobs = [(d, v, s, scales) for d, v in keys for s in range(args.seeds)]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn"),
                             max_tasks_per_child=20) as ex:
        all_rows = list(ex.map(_one, jobs, chunksize=1))
    print(f"[presim] {len(all_rows)} fits in {time.time() - t1:.0f} s", flush=True)

    rng = np.random.default_rng(20261121)
    results = []
    for i, ((nm, nh, nt), v) in enumerate(keys):
        rows = all_rows[i * args.seeds:(i + 1) * args.seeds]
        s = _summarize(rows, rng)
        results.append({"n_models": nm, "n_harnesses": nh, "n_tasks": nt, "k_trials": K_TRIALS,
                        "n_trials": nm * nh * nt * K_TRIALS, "variant": v,
                        "planned": (nm, nh, nt) == DESIGNS[0] and v == "eb"} | s)
        eta = s.get("pooled", {}).get("eta", {}).get("pooled_r", float("nan"))
        print(f"[presim] {nm}x{nh}x{nt} {v}: eta pooled r = {eta:.3f} "
              f"ci={s.get('eta_pooled_r_ci95')} failed={s['n_failed_fits']}/{s['n_grids']} "
              f"sigma_floor={s.get('frac_sigma_eta_at_floor')} pass={s['pass']}", flush=True)
    res = {
        "threshold": THRESHOLD,
        "generator_scales": scales,
        "designs": results,
        "planned_pass": next((r["pass"] for r in results if r["planned"]), None),
        "note": "Recovery is pooled over all converged grids. Same bar as Gate 2C (r >= 0.92). "
                "A design passes only if at most 5% of grids fail to fit.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / args.out).write_text(json.dumps(res, indent=2) + "\n")
    print("planned design passes:", res["planned_pass"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
