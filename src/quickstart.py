"""Quickstart: a few-minute CPU check that the shipped results reproduce.

Usage (from the project root):
    python -m src.quickstart                 # about 2-4 min on a 4-8 core laptop
    python -m src.quickstart --with-tests    # also run the pytest suite (+~1.5 min)

What it does, without touching any shipped artifact under outputs/phase*/:
  1. Loads data/processed/ and checks the panel size and abort rates against
     outputs/phase1/phase1_audit_summary.json.
  2. Refits Hurdle-BB-IRT and the two IRT baselines on a few leave-pair-out
     (LOPO) folds and checks the new predictions against the shipped
     outputs/phase3/holdout_predictions.parquet.
  3. Recomputes the headline LOPO RMSE table from the shipped predictions
     and checks it against outputs/phase3/gate3a_holdout.json.
  4. Optionally runs pytest.
It writes outputs/quickstart/quickstart_report.json and exits non-zero if a
check fails. The full pipeline (every fold, table, figure, and the paper) is
`bash scripts/reproduce_all.sh` (about 30 min on 24 cores).
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval import holdout_splits as hs  # noqa: E402
from src.eval import run_phase3 as p3  # noqa: E402

DATA = ROOT / "data" / "processed"
P1 = ROOT / "outputs" / "phase1"
P3 = ROOT / "outputs" / "phase3"
OUT = ROOT / "outputs" / "quickstart"

QS_MODELS = ("HurdleBBIRT", "BinarizedBackboneScaffoldIRT", "ClampedBetaIRT")
# Fixed folds: the first three LOPO pairs in sorted order, K0 = 0.
N_FOLDS = 3
PRED_COLS = ("pass_pow_k_raw", "pass_at_k_raw", "wedge_raw")
PRED_TOL = 1e-3   # refit vs shipped prediction, max abs difference
RMSE_TOL = 1e-9   # recomputed vs shipped RMSE from the same predictions
PANEL_TOL = 1e-12


def _line(name: str, ok: bool, detail: str) -> dict:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)
    return {"check": name, "pass": bool(ok), "detail": detail}


def check_panel() -> list[dict]:
    print("\n1. Data panel (data/processed vs outputs/phase1)", flush=True)
    ref = json.loads((P1 / "phase1_audit_summary.json").read_text())
    trials = pd.read_parquet(DATA / "trials_tb2.parquet")
    cells = pd.read_parquet(DATA / "cells_tb2.parquet")
    two = cells[cells["in_2core"].astype(bool)]
    res = []
    res.append(_line("n_trials", len(trials) == ref["panel"]["n_trials"],
                     f"{len(trials):,} trials (shipped {ref['panel']['n_trials']:,})"))
    dims = (two.model_id.nunique(), two.harness_id.nunique(),
            two[["model_id", "harness_id"]].drop_duplicates().shape[0], len(two))
    g1b = ref["gate_1b_graph"]
    want = (g1b["two_core_n_models"], g1b["two_core_n_harnesses"], g1b["two_core_n_edges"],
            ref["panel"]["n_cells_2core"])
    res.append(_line("2-core panel", dims == want,
                     f"{dims[0]} models x {dims[1]} harnesses, {dims[2]} pairs, {dims[3]:,} cells"))
    p_abort = ref["gate_1c_signal"]["p_abort_harbor_exact_labels"]
    res.append(_line("Harbor exact abort rate", 0.10 <= p_abort <= 0.20,
                     f"P(Z=0) = {p_abort:.3f} on exact Harbor labels"))
    return res


def check_refit(workers: int) -> list[dict]:
    print(f"\n2. Refit {len(QS_MODELS)} models on {N_FOLDS} LOPO folds ({workers} workers)", flush=True)
    cells_all = pd.read_parquet(DATA / "cells_tb2.parquet")
    cells = cells_all[cells_all["in_2core"].astype(bool)].reset_index(drop=True)
    trials = hs.select_canonical_trials(pd.read_parquet(DATA / "trials_tb2.parquet"), cells)
    targets = hs.build_target_cells(trials, k=p3.K, k0=2)
    folds = [f for f in hs.lopo_folds(cells, targets, k0_values=(0,))][:N_FOLDS]
    for f in folds:
        hs.assert_no_leakage(f)
    jobs = [(f.name, f.protocol, f.k0, m, f.train, f.query) for f in folds for m in QS_MODELS]
    import multiprocessing as mp

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        new = pd.concat(list(ex.map(p3._worker, jobs, chunksize=1)), ignore_index=True)
    print(f"  {len(jobs)} fits in {time.time() - t0:.0f} s", flush=True)
    shipped = pd.read_parquet(P3 / "holdout_predictions.parquet")
    keys = hs.KEYS + ["fold", "model"]
    m = new.merge(shipped, on=keys, suffixes=("_new", "_shipped"), how="left")
    res = []
    for model in QS_MODELS:
        g = m[m.model == model]
        diffs = [np.nanmax(np.abs(g[f"{c}_new"] - g[f"{c}_shipped"])) for c in PRED_COLS]
        worst = float(max(diffs))
        ok = bool(len(g) > 0 and g[[f"{c}_shipped" for c in PRED_COLS]].notna().all().all() and worst <= PRED_TOL)
        res.append(_line(f"refit {model}", ok, f"{len(g)} cells, max |new - shipped| = {worst:.2e}"))
    return res


def check_headline() -> list[dict]:
    print("\n3. Headline LOPO RMSE table (shipped predictions vs gate3a_holdout.json)", flush=True)
    cells_all = pd.read_parquet(DATA / "cells_tb2.parquet")
    cells = cells_all[cells_all["in_2core"].astype(bool)].reset_index(drop=True)
    trials = hs.select_canonical_trials(pd.read_parquet(DATA / "trials_tb2.parquet"), cells)
    targets = hs.build_target_cells(trials, k=p3.K, k0=2)
    preds = pd.read_parquet(P3 / "holdout_predictions.parquet")
    preds = preds[(preds.protocol == "lopo") & (preds.k0 == 0)]
    # RMSE does not depend on the bootstrap; 200 replicates keep this fast.
    p3.N_BOOT = 200
    tables = p3.holdout_tables(preds, targets)
    g3a = json.loads((P3 / "gate3a_holdout.json").read_text())
    res = []
    rows = []
    for metric in ("pass_pow_k", "wedge"):
        for b in p3.GATE3A_BASELINES:
            pr = tables["lopo_k0=0"]["full"][metric][b]["paired_vs_reference"]
            want = g3a[f"lopo_k0=0|full|{metric}|vs_{b}"]
            ok = abs(pr["rmse_a"] - want["hurdle_rmse"]) <= RMSE_TOL and abs(pr["rmse_b"] - want["baseline_rmse"]) <= RMSE_TOL
            rows.append((metric, b, pr["rmse_a"], pr["rmse_b"]))
            res.append(_line(f"{metric} vs {b}", ok,
                             f"Hurdle {pr['rmse_a']:.3f} vs baseline {pr['rmse_b']:.3f}"))
    return res


def run_tests() -> list[dict]:
    print("\n4. pytest", flush=True)
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/"],
                       cwd=ROOT, capture_output=True, text=True)
    tail = (r.stdout.strip().splitlines() or ["(no output)"])[-1]
    return [_line("pytest", r.returncode == 0, tail)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=max(1, min(len(QS_MODELS) * N_FOLDS, os.cpu_count() or 1)))
    ap.add_argument("--with-tests", action="store_true", help="also run pytest (about 1.5 min)")
    args = ap.parse_args(argv)
    t0 = time.time()
    checks = check_panel() + check_refit(args.workers) + check_headline()
    if args.with_tests:
        checks += run_tests()
    n_pass = sum(c["pass"] for c in checks)
    secs = time.time() - t0
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"n_checks": len(checks), "n_pass": n_pass, "all_pass": n_pass == len(checks),
              "seconds": round(secs, 1), "workers": args.workers, "checks": checks}
    (OUT / "quickstart_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nquickstart: {n_pass}/{len(checks)} checks passed in {secs:.0f} s "
          f"-> outputs/quickstart/quickstart_report.json", flush=True)
    return 0 if n_pass == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
