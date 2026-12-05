"""Pick 30 stratified Terminal-Bench 2.0 tasks for the post-course Phase 5 grid.

Offline and free: uses only Phase 1 artifacts and the Phase 3 full-data fit.
Strata: quintiles of the Hurdle-BB-IRT difficulty b_i crossed with a binary
"crash-prone" flag (task survival effect gamma_i below the median). We draw
tasks evenly across the 10 strata, cheapest first inside a stratum, so the
pilot can stay under $0.05 per trial.

Usage:
    .venv/bin/python experiments/harbor_grid/select_30_tasks.py [--n 30] [--pilot 10]
Writes experiments/harbor_grid/tasks_30.txt and tasks_pilot_10.txt.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
import sys  # noqa: E402

sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--pilot", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261118)
    args = ap.parse_args()
    cells = pd.read_parquet(ROOT / "data/processed/cells_tb2.parquet")
    trials = pd.read_parquet(ROOT / "data/processed/trials_tb2.parquet")
    from src.models.hurdle_bb_irt import HurdleBetaBinomialIRT, HurdleConfig

    fit = HurdleBetaBinomialIRT(config=HurdleConfig(eb_iters=8)).fit(
        cells[["model_id", "harness_id", "task_id", "K_total", "K_clean", "S_sem"]])
    p = fit.get_params()
    df = pd.DataFrame({"task_id": p["b"].index, "b": p["b"].values, "gamma": p["gamma"].reindex(p["b"].index).values})
    cost = trials.groupby("task_id")["cost_usd"].median().rename("median_cost_usd")
    df = df.merge(cost, on="task_id", how="left")
    df["b_q"] = pd.qcut(df["b"].rank(method="first"), 5, labels=False)
    df["crash_prone"] = (df["gamma"] < df["gamma"].median()).astype(int)
    rng = np.random.default_rng(args.seed)
    picked = []
    strata = sorted(df.groupby(["b_q", "crash_prone"]).groups.keys())
    per = int(np.ceil(args.n / len(strata)))
    for s in strata:
        g = df[(df.b_q == s[0]) & (df.crash_prone == s[1])].sort_values("median_cost_usd")
        picked += list(g.task_id.iloc[:per])
    picked = picked[: args.n]
    pilot = list(rng.choice(picked, size=min(args.pilot, len(picked)), replace=False))
    (HERE / "tasks_30.txt").write_text("\n".join(picked) + "\n")
    (HERE / "tasks_pilot_10.txt").write_text("\n".join(pilot) + "\n")
    meta = df[df.task_id.isin(picked)].to_dict(orient="records")
    (HERE / "tasks_30_meta.json").write_text(json.dumps(meta, indent=2, default=float) + "\n")
    print(f"wrote {len(picked)} tasks ({len(pilot)} pilot) to {HERE}")


if __name__ == "__main__":
    main()
