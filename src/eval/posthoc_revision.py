"""Post hoc (exploratory) analyses added after the external review.

None of these analyses was in the pre-analysis plan. The pre-registered
outputs (gate3a_holdout.json, rlvr_wedge_selection.json,
cost_allocator_ab.json, stratified_bounds.json) stay unchanged. Every JSON
written here starts with "posthoc_" and carries "status": "post hoc".

Usage (from the project root):
    .venv_repro/bin/python -m src.eval.posthoc_revision --part all --workers 8

Parts:
    significance  symmetric two-sided significance for every Hurdle-vs-baseline
                  comparison, task x model sensitivity, Holm / Bonferroni on
                  the 8 Gate 3A rows -> posthoc_significance.json
    rlvr_refit    refit Hurdle-BB-IRT on the 95 LOPO K0=2 folds and store the
                  fresh G=3 predictions -> posthoc_rlvr_k0_2_fresh_preds.parquet
    rlvr          matched RLVR selectors (fresh G=3 wedge at K0=2, raw and
                  semantic wedge, per-model "p1 closest to 50%") -> posthoc_rlvr.json
    ab            A/B planner with one task-resampling model for analytic and
                  bootstrap power -> posthoc_ab_estimand.json
    bounds        stratified-bound nesting fix (log-spaced grid) -> posthoc_bounds_fix.json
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
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval import holdout_splits as hs  # noqa: E402
from src.eval import metrics as mt  # noqa: E402
from src.eval import run_phase3 as rp  # noqa: E402

OUT = rp.OUT
DATA = rp.DATA
SEED = rp.SEED
N_BOOT = rp.N_BOOT
K = rp.K
HURDLE = rp.HURDLE
STATUS = "post hoc (exploratory); not in the pre-analysis plan"
FRESH_PRED_FILE = "posthoc_rlvr_k0_2_fresh_preds.parquet"
LP_TOL = 1e-10  # HiGHS feasibility tolerance for the exact identification LP (post hoc)


def load_panel():
    cells_all = pd.read_parquet(DATA / "cells_tb2.parquet")
    cells = cells_all[cells_all["in_2core"].astype(bool)].reset_index(drop=True)
    trials = hs.select_canonical_trials(pd.read_parquet(DATA / "trials_tb2.parquet"), cells)
    targets = hs.build_target_cells(trials, k=K, k0=2)
    return cells, trials, targets


# ---------------------------------------------------------------------------
# RLVR refit: fresh G=3 predictions at K0=2
# ---------------------------------------------------------------------------


def _fresh_worker(args):
    fold_name, train, query = args
    import torch

    torch.set_num_threads(1)
    reg = rp.model_registry(fast=True)
    cls, kw = reg[HURDLE]
    model = cls(**kw)
    model.fit(train)
    q = query[hs.KEYS].reset_index(drop=True)
    probe = query[["K0_total", "K0_clean", "S0_sem"]].reset_index(drop=True)
    g_fresh = K - 2
    tot = model.predict(q, k=K, probe=probe, mode="total")
    fr = model.predict(q, k=g_fresh, probe=probe, mode="fresh")
    out = q.copy()
    for c in ("wedge_raw", "wedge_sem", "p1_raw", "p1_sem"):
        out[c + "_total5"] = tot[c].to_numpy()
        out[c + "_fresh3"] = fr[c].to_numpy()
    out["fold"] = fold_name
    return out


def run_rlvr_refit(cells, targets, workers: int) -> pd.DataFrame:
    import multiprocessing as mp

    folds = [f for f in hs.lopo_folds(cells, targets, k0_values=(2,))]
    for f in folds:
        hs.assert_no_leakage(f)
    jobs = [(f.name, f.train, f.query) for f in folds]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"), max_tasks_per_child=12) as ex:
        res = list(ex.map(_fresh_worker, jobs, chunksize=1))
    preds = pd.concat(res, ignore_index=True)
    print(f"[posthoc] {len(jobs)} K0=2 Hurdle refits in {time.time() - t0:.0f}s", flush=True)
    preds.to_parquet(OUT / FRESH_PRED_FILE, index=False)
    return preds


# ---------------------------------------------------------------------------
# Part 1: symmetric significance
# ---------------------------------------------------------------------------


def block_arrays(preds: pd.DataFrame, targets: pd.DataFrame) -> Dict[str, Dict]:
    """Per holdout block: aligned predictions, targets, clusters and masks.

    Mirrors run_phase3.holdout_tables cell for cell (same order, same finite
    mask, same cost-logged subset), so the pre-registered p-values reproduce.
    """
    blocks = {}
    for (protocol, k0), g in preds.groupby(["protocol", "k0"]):
        models = sorted(g.model.unique(), key=lambda m: (m != HURDLE, m))
        ref = g[g.model == HURDLE][hs.KEYS + ["fold"]].reset_index(drop=True)
        tgt = ref.merge(targets, on=hs.KEYS, how="left")
        pb = {}
        for m in models:
            pm = ref.merge(g[g.model == m], on=hs.KEYS + ["fold"], how="left")
            pb[m] = {name: pm[col].to_numpy(float) for name, (col, _) in rp.METRICS.items()}
        td = {name: tgt[tcol].to_numpy(float) for name, (_, tcol) in rp.METRICS.items() if tcol}
        td["pass_at_1"] = (tgt["y_pass_at_1"] if k0 == 0 else tgt["y_pass_at_1_rem"]).to_numpy(float)
        finite = np.all([np.isfinite(pb[m][x]) for m in models for x in rp.METRICS], axis=0)
        blocks[f"{protocol}_k0={k0}"] = {
            "models": models, "preds": pb, "targets": td,
            "task": tgt["task_id"].to_numpy(),
            "pair": (tgt["model_id"] + "|" + tgt["harness_id"]).to_numpy(),
            "model": tgt["model_id"].to_numpy(),
            "masks": {"full": finite, "cost_logged": finite & tgt["cost_logged_all"].to_numpy(bool)},
        }
    return blocks


CLUSTERINGS = {"task_x_pair": "pair", "task_x_model": "model"}


def run_significance(preds: pd.DataFrame, targets: pd.DataFrame, n_boot: int = N_BOOT) -> Dict:
    blocks = block_arrays(preds, targets)
    comps: Dict[str, Dict] = {}
    meta = {}
    for bkey, b in blocks.items():
        for subset, mask in b["masks"].items():
            meta[f"{bkey}|{subset}"] = {
                "n_cells": int(mask.sum()), "n_tasks": int(len(np.unique(b["task"][mask]))),
                "n_pairs": int(len(np.unique(b["pair"][mask]))), "n_models": int(len(np.unique(b["model"][mask]))),
            }
            # Loop clustering outermost so the cached bootstrap weights are reused.
            for cname, ccol in CLUSTERINGS.items():
                cl1, cl2 = b["task"][mask], b[ccol][mask]
                for metric in rp.METRICS:
                    tgt = b["targets"][metric][mask]
                    pa = b["preds"][HURDLE][metric][mask]
                    for base in b["models"]:
                        if base == HURDLE:
                            continue
                        r = mt.symmetric_paired_test(pa, b["preds"][base][metric][mask], tgt, cl1, cl2,
                                                     n_boot=n_boot, seed=SEED)
                        key = f"{bkey}|{subset}|{metric}|vs_{base}"
                        e = comps.setdefault(key, {"block": bkey, "subset": subset, "metric": metric,
                                                   "baseline": base, "hurdle_rmse": r["rmse_a"],
                                                   "baseline_rmse": r["rmse_b"], "diff": r["diff_a_minus_b"]})
                        e[cname] = {"ci95": [r["ci_low"], r["ci_high"]], "p_two_sided": r["p_two_sided"],
                                    "p_one_sided_hurdle_better": r["p_one_sided_a_better"],
                                    "p_one_sided_baseline_better": r["p_one_sided_b_better"],
                                    "verdict": r["verdict"].replace("a_better", "hurdle_better").replace("b_better", "baseline_better")}
    # Gate 3A family (8 pre-registered rows: LOPO K0 in {0, 2}, full, Pass^5 and wedge, 2 baselines).
    g3a_keys = [f"lopo_k0={k0}|full|{m}|vs_{b}" for k0 in (0, 2) for m in ("pass_pow_k", "wedge")
                for b in rp.GATE3A_BASELINES]
    shipped = json.loads((OUT / "gate3a_holdout.json").read_text()) if (OUT / "gate3a_holdout.json").exists() else {}
    fam = {}
    for label, getter in (("one_sided_task_x_pair", lambda e: e["task_x_pair"]["p_one_sided_hurdle_better"]),
                          ("two_sided_task_x_pair", lambda e: e["task_x_pair"]["p_two_sided"]),
                          ("one_sided_task_x_model", lambda e: e["task_x_model"]["p_one_sided_hurdle_better"]),
                          ("two_sided_task_x_model", lambda e: e["task_x_model"]["p_two_sided"])):
        p = np.array([getter(comps[k]) for k in g3a_keys])
        holm, bonf = mt.holm_adjust(p), mt.bonferroni_adjust(p)
        fam[label] = {
            "rows": {k: {"p": float(pi), "p_holm": float(h), "p_bonferroni": float(bo),
                         "pass_raw_0.05": bool(pi < 0.05), "pass_holm_0.05": bool(h < 0.05),
                         "pass_bonferroni_0.05": bool(bo < 0.05)}
                     for k, pi, h, bo in zip(g3a_keys, p, holm, bonf)},
            "n_pass_raw": int((p < 0.05).sum()), "n_pass_holm": int((holm < 0.05).sum()),
            "n_pass_bonferroni": int((bonf < 0.05).sum()),
        }
    repro = {k: {"shipped_p": shipped[k]["p"], "posthoc_p": comps[k]["task_x_pair"]["p_one_sided_hurdle_better"]}
             for k in g3a_keys if k in shipped}
    max_dev = max((abs(v["shipped_p"] - v["posthoc_p"]) for v in repro.values()), default=None)
    # Cost-logged versions of the same 8 rows (not in the pre-registered family).
    cl_rows = {k.replace("|full|", "|cost_logged|"): comps[k.replace("|full|", "|cost_logged|")]["task_x_pair"]
               for k in g3a_keys}
    # Exploratory GLMM family: 4 blocks x 4 metrics, full table, two-sided.
    glmm_keys = [k for k in comps if k.endswith(f"|vs_{rp.GLMM}") and "|full|" in k]
    pg = np.array([comps[k]["task_x_pair"]["p_two_sided"] for k in glmm_keys])
    glmm_fam = {k: {"diff": comps[k]["diff"], "ci95": comps[k]["task_x_pair"]["ci95"],
                    "p_two_sided": float(p), "p_holm": float(h), "verdict": comps[k]["task_x_pair"]["verdict"],
                    "p_two_sided_task_x_model": comps[k]["task_x_model"]["p_two_sided"]}
                for k, p, h in zip(glmm_keys, pg, mt.holm_adjust(pg))}
    verdicts = pd.Series([e["task_x_pair"]["verdict"] for e in comps.values()])
    by_block = {}
    for e in comps.values():
        d = by_block.setdefault(f"{e['block']}|{e['subset']}", {})
        for cname in CLUSTERINGS:
            dd = d.setdefault(cname, {"hurdle_better": 0, "no_significant_difference": 0, "baseline_better": 0})
            dd[e[cname]["verdict"]] += 1
    return {
        "status": STATUS,
        "rule": ("two-sided 95% percentile CI of RMSE(Hurdle) - RMSE(baseline) from a paired two-way "
                 f"task x pair pigeonhole bootstrap, {n_boot} replicates, seed {SEED}; the same rule marks "
                 "Hurdle better (CI < 0) and baseline better (CI > 0). p_two_sided = min(1, 2 min(p_hurdle_better, "
                 "p_baseline_better)) with (1 + count) / (1 + B)."),
        "sensitivity": "task x model clustering (pairs sharing a model are one cluster), same draws scheme and seed",
        "blocks": meta,
        "comparisons": comps,
        "n_comparisons": len(comps),
        "verdict_counts_task_x_pair": verdicts.value_counts().to_dict(),
        "verdict_counts_by_block": by_block,
        "gate3a_family": {
            "note": ("The 8 pre-registered Gate 3A rows. The pre-registered test is one-sided; Holm and "
                     "Bonferroni adjustments are post hoc."),
            "rows": g3a_keys, **fam,
            "reproduces_gate3a_holdout_json": {"max_abs_p_diff": max_dev, "rows": repro},
            "cost_logged_same_rows_task_x_pair": cl_rows,
        },
        "glmm_family_exploratory": {
            "note": "Hurdle vs Binomial GLMM, 4 blocks x 4 metrics, full table; Holm over these 16 two-sided tests",
            "rows": glmm_fam,
        },
    }


# ---------------------------------------------------------------------------
# Part 2: RLVR prompt selection with matched selectors
# ---------------------------------------------------------------------------

RLVR_BASELINES = ("TwoPLIRT", "BinarizedBackboneScaffoldIRT", "ClampedBetaIRT", rp.GLMM,
                  "EmpiricalPassAt1PlugIn", "SingleHarnessBetaBinomial")


def closest_to_half_mask(p, n_sel: int) -> np.ndarray:
    """Top-n_sel tasks by predicted pass rate closest to 0.5 (stable ties)."""
    from src.design import cost_allocator as ca

    return ca.top_n_mask(-np.abs(np.asarray(p, float) - 0.5), n_sel)


def _pair_bootstrap(df: pd.DataFrame, a: str, b: str, n_boot: int, rng) -> Dict:
    d = (df[a] - df[b]).to_numpy(float)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    bs = d[idx].mean(axis=1)
    pv = mt.bootstrap_p_values(bs)
    return {"mean_diff": float(d.mean()), "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
            "p_two_sided": pv["p_two_sided"]}


def run_rlvr_posthoc(preds: pd.DataFrame, fresh: pd.DataFrame, targets: pd.DataFrame, cells: pd.DataFrame,
                     n_boot: int = N_BOOT) -> Dict:
    """Realized mixed-group rate of the selected tasks, per held-out pair.

    Every selector picks the same number of tasks per pair (n_sel = number of
    tasks that pass the historical 30-70% filter). At K0=0 the group is the
    5 deployment trials and the Hurdle wedge is the k=5 cold-start wedge. At
    K0=2 the group is the G=3 fresh trials after the probe, and the matched
    selector is the fresh k=3 wedge from the refit (the shipped run ranked by
    the mode="total" k=5 wedge). Pass-rate selectors use p1 (posterior mean
    per-trial raw pass rate, which does not depend on mode or k).
    """
    from src.design import cost_allocator as ca

    lopo = preds[preds.protocol == "lopo"]
    out = {}
    rng = np.random.default_rng(SEED)
    for k0 in (0, 2):
        g = lopo[lopo.k0 == k0]
        h = g[g.model == HURDLE].merge(targets, on=hs.KEYS, how="left")
        if k0 == 2:
            fr = fresh[hs.KEYS + ["wedge_raw_fresh3", "wedge_sem_fresh3", "wedge_raw_total5", "wedge_sem_total5",
                                  "p1_raw_fresh3"]]
            h = h.merge(fr, on=hs.KEYS, how="left")
            dev = float(np.nanmax(np.abs(h["wedge_raw_total5"] - h["wedge_raw"])))
            dev_sem = float(np.nanmax(np.abs(h["wedge_sem_total5"] - h["wedge_sem"])))
            dev_p1 = float(np.nanmax(np.abs(h["p1_raw_fresh3"] - h["p1_raw"])))
        base_p1 = {b: g[g.model == b][hs.KEYS + ["p1_raw"]].rename(columns={"p1_raw": f"p1__{b}"})
                   for b in RLVR_BASELINES}
        for b, dfb in base_p1.items():
            h = h.merge(dfb, on=hs.KEYS, how="left")
        rows = []
        for (m, hh), gp in h.groupby(["model_id", "harness_id"]):
            other = cells[~((cells.model_id == m) & (cells.harness_id == hh))]
            hist = other.groupby("task_id").apply(lambda x: x.S_sem.sum() / x.K_total.sum(), include_groups=False)
            hist_v = hist.reindex(gp.task_id).to_numpy()
            if k0 == 0:
                succ, tr = gp["S5"].to_numpy(), np.full(len(gp), K)
                clean = gp["K5_clean"].to_numpy()
            else:
                succ, tr = gp["S_rem"].to_numpy(), gp["K_rem"].to_numpy()
                clean = (gp["K5_clean"] - gp["K0_clean"]).to_numpy()
            realized = ca.mixed_group_rate(succ, tr)
            realized_sem = np.where(clean >= 2, ca.mixed_group_rate(succ, np.maximum(clean, 1)), 0.0)
            nd_mask = ca.ndzomga_filter(hist_v)
            n_sel = int(nd_mask.sum())
            if n_sel == 0:
                continue
            if k0 == 0:
                w_sem, w_raw = gp["wedge_sem"].to_numpy(), gp["wedge_raw"].to_numpy()
            else:
                w_sem, w_raw = gp["wedge_sem_fresh3"].to_numpy(), gp["wedge_raw_fresh3"].to_numpy()
            sel = {
                "hist_30_70": nd_mask,
                "wedge_sem_hurdle": ca.top_n_mask(w_sem, n_sel),
                "wedge_raw_hurdle": ca.top_n_mask(w_raw, n_sel),
                "closest50_p1_HurdleBBIRT": closest_to_half_mask(gp["p1_raw"], n_sel),
                "closest50_psem_HurdleBBIRT": closest_to_half_mask(gp["p1_sem"], n_sel),
            }
            for b in RLVR_BASELINES:
                sel[f"closest50_p1_{b}"] = closest_to_half_mask(gp[f"p1__{b}"], n_sel)
            if k0 == 2:
                p_emp = (gp["S0_sem"] / gp["K0_total"]).to_numpy()
                sel["probe_30_70"] = ca.top_n_mask(-np.abs(p_emp - 0.5) - 1e-3 * np.abs(hist_v - 0.5), n_sel)
                sel["shipped_wedge_sem_total5"] = ca.top_n_mask(gp["wedge_sem"].to_numpy(), n_sel)
                sel["shipped_wedge_raw_total5"] = ca.top_n_mask(gp["wedge_raw"].to_numpy(), n_sel)
            row = {"model_id": m, "harness_id": hh, "n_selected": n_sel, "n_tasks": len(gp),
                   "raw__all_tasks": float(realized.mean()), "sem__all_tasks": float(realized_sem.mean())}
            for name, mask in sel.items():
                row["raw__" + name] = float(realized[mask].mean())
                row["sem__" + name] = float(realized_sem[mask].mean())
            rows.append(row)
        df = pd.DataFrame(rows)
        names = [c[5:] for c in df.columns if c.startswith("raw__")]
        res = {"n_pairs": int(len(df)), "group_size": K if k0 == 0 else K - 2,
               "mean_mixed_rate_raw": {n: float(df["raw__" + n].mean()) for n in names},
               "mean_mixed_rate_semantic": {n: float(df["sem__" + n].mean()) for n in names}}
        contrasts = {}
        for fam in ("raw", "sem"):
            for a in ("wedge_sem_hurdle", "wedge_raw_hurdle", "closest50_p1_HurdleBBIRT"):
                for b in names:
                    if b == a or b == "all_tasks":
                        continue
                    contrasts[f"{fam}|{a}_minus_{b}"] = _pair_bootstrap(df, f"{fam}__{a}", f"{fam}__{b}", n_boot, rng)
        res["paired_bootstrap_over_pairs"] = contrasts
        best_base = max(RLVR_BASELINES, key=lambda b: res["mean_mixed_rate_raw"][f"closest50_p1_{b}"])
        res["best_baseline_p1_selector_raw"] = {"model": best_base,
                                                "rate": res["mean_mixed_rate_raw"][f"closest50_p1_{best_base}"]}
        if k0 == 2:
            res["refit_check"] = {"max_abs_wedge_raw_total5_minus_shipped": dev,
                                  "max_abs_wedge_sem_total5_minus_shipped": dev_sem,
                                  "max_abs_p1_raw_fresh_minus_shipped": dev_p1,
                                  "frac_cells_total5_wedge_raw_eq_1": float((h["wedge_raw"] == 1).mean()),
                                  "n_cells_total5_wedge_raw_eq_1": int((h["wedge_raw"] == 1).sum()),
                                  "frac_cells_total5_wedge_sem_eq_1": float((h["wedge_sem"] == 1).mean()),
                                  "n_cells": int(len(h)),
                                  "note": ("mode='total' k=5 counts the 2 probe runs inside the 5, so a mixed probe "
                                           "pins the k=5 wedge to 1 although the G=3 fresh group can still be pure")}
        res["per_pair"] = rows
        out[f"lopo_k0={k0}"] = res
    out["status"] = STATUS
    out["selectors"] = {
        "hist_30_70": "historical 30-70% pass-rate filter from all other pairs (defines n_sel)",
        "wedge_sem_hurdle / wedge_raw_hurdle": "Hurdle semantic / raw predicted wedge; K0=0: k=5 cold start; K0=2: fresh k=3",
        "closest50_p1_<model>": "predicted raw per-trial pass rate p1 closest to 0.5, per held-out pair",
        "closest50_psem_HurdleBBIRT": "Hurdle semantic pass rate closest to 0.5",
        "probe_30_70": "K0=2 only: empirical probe pass rate closest to 0.5 (hist tie-break)",
        "shipped_wedge_*_total5": "K0=2 only: the shipped (mismatched) mode='total' k=5 wedge, for comparison",
        "raw / semantic": "realized mixing of raw outcomes / of surviving trials only",
    }
    out["bootstrap"] = f"paired over held-out pairs, {n_boot} replicates, seed {SEED}, two-sided percentile CI"
    return out


# ---------------------------------------------------------------------------
# Part 3: A/B planner estimand alignment
# ---------------------------------------------------------------------------

AB_CONFIGS = {
    # name: (bootstrap task sampling, analytic population, matched?)
    "shipped_mismatched": ("with_replacement", "finite", False),
    "matched_fixed_benchmark": ("without_replacement", "finite_fixed_cells", True),
    "matched_superpopulation": ("with_replacement", "infinite", True),
}


def _pair_type(a, b) -> str:
    if a[0] == b[0]:
        return "same_model"
    if a[1] == b[1]:
        return "same_harness"
    return "disjoint"


def _calib_summary(cal: pd.DataFrame, n_tasks_total: int) -> Dict:
    if cal.empty:
        return {}
    err = cal.analytic - cal.empirical
    full = cal[(cal.n_tasks == n_tasks_total) & (cal.k == 5)]
    ferr = full.analytic - full.empirical
    return {
        "n_points": int(len(cal)), "mean_abs_error": float(err.abs().mean()),
        "mean_signed_error": float(err.mean()), "corr": float(np.corrcoef(cal.analytic, cal.empirical)[0, 1]),
        "mae_89x5": float(ferr.abs().mean()), "mean_signed_error_89x5": float(ferr.mean()),
        "median_analytic_89x5": float(full.analytic.median()), "median_empirical_89x5": float(full.empirical.median()),
        "frac_pairs_empirical_89x5_power_ge_80": float((full.empirical >= 0.8).mean()),
        "frac_pairs_analytic_89x5_power_ge_80": float((full.analytic >= 0.8).mean()),
    }


def run_ab_estimand(cells, trials, preds, sigma_nu: float, max_pairs: int = 60, n_rep: int = 300) -> Dict:
    """Re-run run_phase3.run_empirical_ab under three resampling models.

    Same 60 real agent pairs, same designs, same out-of-sample anchors and
    seed as the shipped check. Only the task-resampling model changes, and
    the analytic formula uses the matching variance.
    """
    from src.design import cost_allocator as ca

    cin = rp.cost_inputs(trials)
    anchors = rp._anchor_table(preds, None, cells)
    tasks = sorted(cells.task_id.unique())
    t5 = trials.sort_values(hs.KEYS + ["trial_idx"]).copy()
    t5["rank"] = t5.groupby(hs.KEYS).cumcount()
    t5 = t5[t5["rank"] < 5]
    ycube, costs = {}, {}
    for (m, h), g in t5.groupby(["model_id", "harness_id"]):
        piv = g.pivot_table(index="task_id", columns="rank", values="Y_raw", aggfunc="first").reindex(tasks)
        if piv.shape[1] < 5 or piv.isna().any().any():
            continue
        ycube[(m, h)] = piv.to_numpy(float)
        c = pd.DataFrame({"model_id": m, "harness_id": h, "task_id": tasks}).merge(
            g.groupby("task_id")["cost_usd"].mean().rename("c").reset_index(), on="task_id", how="left")
        costs[(m, h)] = c["c"].fillna(c["c"].median()).to_numpy(float)
    agents = sorted(ycube)
    p1 = {a: ycube[a].mean() for a in agents}
    cand = [(a, b) for i, a in enumerate(agents) for b in agents[i + 1:] if 0.03 <= abs(p1[a] - p1[b]) <= 0.07]
    rng = np.random.default_rng(SEED)
    pick = [cand[j] for j in sorted(rng.choice(len(cand), size=min(max_pairs, len(cand)), replace=False))]
    designs = [(i, k) for i in (10, 20, 30, 45, 60, 75, len(tasks)) for k in (1, 2, 3, 4, 5)]
    calib = {name: [] for name in AB_CONFIGS}
    var_diag = []
    emp_cache = {}
    for (a, b) in pick:
        if p1[a] > p1[b]:
            a, b = b, a
        tp = rp._anchor_params(anchors, cin, a[0], a[1], tasks)
        if tp is None:
            continue
        gap = p1[b] - p1[a]
        sh = ca.shift_for_delta(tp, gap, sigma_nu)
        cache = {}
        ptype = _pair_type(a, b)
        d_full = ycube[b].mean(axis=1) - ycube[a].mean(axis=1)
        noise_emp = float(np.mean((ycube[a].mean(1) * (1 - ycube[a].mean(1))
                                   + ycube[b].mean(1) * (1 - ycube[b].mean(1))) / (ycube[a].shape[1] - 1)))
        eff_i, var_g_i, n_alt_i, _ = ca._task_moments(tp.s, tp.mu, tp.rho, sh, False, sigma_nu)
        var_diag.append({"pair": f"{a[0]}|{a[1]} vs {b[0]}|{b[1]}", "pair_type": ptype,
                         "empirical_var_d_k5": float(d_full.var(ddof=1)),
                         "analytic_var_d_k5": float(eff_i.var(ddof=1) + var_g_i.mean() + n_alt_i.mean() / 5),
                         "empirical_gain_spread": float(d_full.var(ddof=1) - noise_emp),
                         "analytic_gain_spread": float(eff_i.var(ddof=1) + var_g_i.mean())})
        for name, (samp, pop, _) in AB_CONFIGS.items():
            if samp not in emp_cache.get((a, b), {}):
                emp_cache.setdefault((a, b), {})[samp] = ca.empirical_ab_power(
                    ycube[a], ycube[b], costs[a], costs[b], designs, n_rep=n_rep, seed=SEED, task_sampling=samp)
            for e in emp_cache[(a, b)][samp]:
                an = ca.design_power_random(tp, e["n_tasks"], e["k"], False, sh, 0.05, cache, sigma_nu,
                                            population=pop)["power"]
                calib[name].append({"pair": f"{a[0]}|{a[1]} vs {b[0]}|{b[1]}", "pair_type": ptype, "gap": gap,
                                    "n_tasks": e["n_tasks"], "k": e["k"], "empirical": e["power"], "analytic": an})
    shipped_path = OUT / "cost_allocator_ab.json"
    shipped = json.loads(shipped_path.read_text())["empirical_validation"]["calibration"] if shipped_path.exists() else None
    res = {}
    for name, (samp, pop, matched) in AB_CONFIGS.items():
        cal = pd.DataFrame(calib[name])
        entry = {"bootstrap_task_sampling": samp, "analytic_population": pop, "matched": matched,
                 **_calib_summary(cal, len(tasks)),
                 "by_pair_type": {pt: {"n_pairs": int(gp.pair.nunique()), **_calib_summary(gp, len(tasks))}
                                  for pt, gp in cal.groupby("pair_type")},
                 "by_design_mean_signed_error": {
                     f"{i}x{kk}": float(v) for (i, kk), v in
                     cal.assign(err=cal.analytic - cal.empirical).groupby(["n_tasks", "k"])["err"].mean().items()}}
        res[name] = entry
    pt_counts = pd.DataFrame(calib["shipped_mismatched"]).drop_duplicates("pair").pair_type.value_counts().to_dict()
    vd = pd.DataFrame(var_diag)
    vd["sd_ratio"] = np.sqrt(vd.empirical_var_d_k5 / vd.analytic_var_d_k5)
    variance_diag = {
        "what": ("Per pair, the across-task variance of the 5-trial paired difference d_i on the real data vs the "
                 "planner's variance S_eff^2 + mean var_g + mean noise / 5 for the same pair (t-test scale)."),
        "median_sd_ratio_empirical_over_analytic": float(vd.sd_ratio.median()),
        "iqr_sd_ratio": [float(vd.sd_ratio.quantile(0.25)), float(vd.sd_ratio.quantile(0.75))],
        "median_empirical_gain_spread": float(vd.empirical_gain_spread.median()),
        "median_analytic_gain_spread": float(vd.analytic_gain_spread.median()),
        "median_sd_ratio_by_pair_type": vd.groupby("pair_type").sd_ratio.median().to_dict(),
        "per_pair": var_diag,
    }
    return {
        "status": STATUS,
        "question": ("Does the planner's analytic power match bootstrap power on real agent pairs when both use "
                     "the same task-resampling model?"),
        "configs": res,
        "variance_diagnostic": variance_diag,
        "primary_corrected": "matched_fixed_benchmark",
        "n_pairs": int(len(pick)), "n_candidate_pairs": int(len(cand)), "n_rep": n_rep, "designs": designs,
        "pair_type_counts": pt_counts,
        "sigma_xi": sigma_nu,
        "reproduces_shipped_calibration": None if shipped is None else {
            "shipped_mean_signed_error": shipped["mean_signed_error"],
            "posthoc_mean_signed_error": res["shipped_mismatched"]["mean_signed_error"],
            "shipped_mae_89x5": shipped["mae_89x5"], "posthoc_mae_89x5": res["shipped_mismatched"]["mae_89x5"]},
        "notes": [
            "shipped_mismatched: analytic applies (1 - I/N) to the task spread; the bootstrap draws tasks with replacement.",
            ("matched_fixed_benchmark: tasks drawn without replacement (all 89 at I = 89) and the analytic variance "
             "keeps only trial noise at I = N (cells and task-by-checkpoint shifts fixed)."),
            ("matched_superpopulation: tasks drawn with replacement and no finite-population factor. The bootstrap "
             "task spread also contains the 5-trial noise of the observed cells, so a small gap remains by design."),
            ("Residual gaps under a matched model come from the model assumptions (constant logit shift plus "
             "sigma_xi, anchor parameters of agent A), not from the resampling scheme. Agent pairs are different "
             "models or harnesses, not checkpoints."),
        ],
    }


# ---------------------------------------------------------------------------
# Part 4: stratified-bound nesting fix
# ---------------------------------------------------------------------------


def _mb_units(mb: pd.DataFrame, n_strata: int = 4):
    """Per (model) unit: true per-problem rates and leave-one-model-out strata
    (full-pool Rasch fit), exactly as run_bound_experiment's exact block."""
    from src.eval import stratified_bounds as sb

    models = sorted(mb["model_id"].unique())
    tasks = sorted(set.intersection(*[set(mb[mb.model_id == m].task_id) for m in models]))
    g = mb[mb.task_id.isin(tasks)]
    pn = g.pivot_table(index="model_id", columns="task_id", values="K_total", aggfunc="sum").loc[models, tasks].to_numpy(np.int64)
    pc = g.pivot_table(index="model_id", columns="task_id", values="S_pass", aggfunc="sum").loc[models, tasks].to_numpy(np.int64)
    units = []
    for mi, m in enumerate(models):
        others = [j for j in range(len(models)) if j != mi]
        _, b = sb.fit_binomial_rasch(pc[others], pn[others])
        units.append((m, pc[mi] / pn[mi], sb.difficulty_strata(b, n_strata)))
    return units


def identification_table(units, grid, n: int = 4, k: int = 64, add_support: bool = False,
                         lp_tol=None) -> Dict:
    from src.eval import stratified_bounds as sb

    per, pw, sw = {}, [], []
    for m, p, st in units:
        pb = sb.identified_interval(p, n, k, None, grid, add_support, lp_tol)
        s_ = sb.identified_interval(p, n, k, st, grid, add_support, lp_tol)
        viol = max(0.0, pb.lower - s_.lower, s_.upper - pb.upper)
        per[f"all/{m}"] = {"pooled_lower": pb.lower, "pooled_upper": pb.upper, "pooled_width": pb.width,
                           "pooled_feasible": pb.feasible, "strat_lower": s_.lower, "strat_upper": s_.upper,
                           "strat_width": s_.width, "strat_feasible": s_.feasible, "nesting_violation": viol}
        pw.append(pb.width)
        sw.append(s_.width)
    return {"pooled_mean_width": float(np.mean(pw)), "strat_mean_width": float(np.mean(sw)),
            "width_reduction_frac": float(1 - np.mean(sw) / np.mean(pw)),
            "max_nesting_violation": float(max(v["nesting_violation"] for v in per.values())),
            "n_units_infeasible": int(sum(not (v["pooled_feasible"] and v["strat_feasible"]) for v in per.values())),
            "per_unit": per}


def run_bounds_fix(workers: int, grid_size: int, finite_reps: int = 100) -> Dict:
    from src.eval import stratified_bounds as sb

    mb = pd.read_parquet(DATA / "monkey_business_counts.parquet")
    units = _mb_units(mb)
    shipped_grid = 801
    fixed_grid = sb.make_grid(grid_size, "loglinear", n_log=grid_size // 4)
    res = {
        "status": STATUS,
        "diagnosis": ("With the pre-registered linear 801-point grid the first interior point is 0.00125. "
                      "For pythia-70m (73% of problems at p = 0, smallest non-zero p = 1e-4) one difficulty "
                      "stratum cannot reproduce its count law, the 1e-9 band fallback is infeasible too, and the "
                      "stratum contributes [0, 1] (strat interval [0.024, 0.274] vs pooled [0.0269, 0.0271]). "
                      "A log-spaced grid removes the infeasibility. Small residual violations (pythia-160m lower "
                      "end, 1.8e-4) remain because count laws near the boundary of the moment space are matched "
                      "only within the HiGHS tolerance (1e-7) on a grid that lacks the true atoms. The fix adds "
                      "the true atoms, sets a 1e-10 tolerance, and retries with the HiGHS interior-point solver "
                      "when the default solver reports numerical difficulties (pythia-70m strata, q_4 about 1e-8)."),
        "fix": (f"grid = linspace(0, 1, {grid_size}) plus {grid_size // 4} geometric points in [1e-9, 0.5] and their "
                "mirror images 1 - x (make_grid(spacing='loglinear')); for the exact (identification) LP also "
                "add the unit's true per-problem rates to the grid and set the HiGHS feasibility tolerance to "
                f"{LP_TOL:g}"),
        "primary": "loglinear_plus_true_support",
        "grid_points": int(len(fixed_grid)),
        "identification_exact": {
            "shipped_linear_801": identification_table(units, shipped_grid),
            "loglinear": identification_table(units, fixed_grid),
            "loglinear_plus_true_support": identification_table(units, fixed_grid, add_support=True, lp_tol=LP_TOL),
        },
    }
    if finite_reps:
        t0 = time.time()
        fs = sb.run_bound_experiment(mb, n=4, k=64, n_reps=finite_reps, n_strata=4, alpha=0.05, seed=SEED,
                                     grid_size=fixed_grid, workers=workers)
        fsr = fs["finite_sample"]
        res["finite_sample_loglinear"] = {kk: fsr[kk] for kk in ("pooled_mean_width", "strat_mean_width",
                                                                "width_reduction_frac", "pooled_coverage",
                                                                "strat_coverage", "pooled_infeasible_frac",
                                                                "strat_infeasible_frac", "n_unit_reps")}
        res["finite_sample_loglinear"]["seconds"] = time.time() - t0
        shipped = OUT / "stratified_bounds.json"
        if shipped.exists():
            s = json.loads(shipped.read_text())
            res["finite_sample_shipped_linear_801"] = {kk: s["finite_sample"][kk] for kk in res["finite_sample_loglinear"]
                                                       if kk in s["finite_sample"]}
    ide = res["identification_exact"]["loglinear_plus_true_support"]
    res["gate3c_recomputed"] = {
        "identification_width_reduction": ide["width_reduction_frac"],
        "identification_pass_ge_0.20": bool(ide["width_reduction_frac"] >= 0.20),
        "finite_sample_width_reduction": res.get("finite_sample_loglinear", {}).get("width_reduction_frac"),
        "note": "post hoc recomputation; the pre-registered Gate 3C result in stratified_bounds.json is unchanged",
    }
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all",
                    choices=["all", "significance", "rlvr_refit", "rlvr", "ab", "bounds"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--bounds-grid", type=int, default=801)
    ap.add_argument("--bounds-reps", type=int, default=100)
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    cells, trials, targets = load_panel()
    if args.part in ("all", "significance"):
        t0 = time.time()
        preds = pd.read_parquet(OUT / "holdout_predictions.parquet")
        rp._json(OUT / "posthoc_significance.json", run_significance(preds, targets))
        print(f"[posthoc] significance {time.time() - t0:.0f}s", flush=True)
    if args.part in ("all", "rlvr_refit"):
        run_rlvr_refit(cells, targets, args.workers)
    if args.part in ("all", "rlvr"):
        t0 = time.time()
        preds = pd.read_parquet(OUT / "holdout_predictions.parquet")
        fresh = pd.read_parquet(OUT / FRESH_PRED_FILE)
        rp._json(OUT / "posthoc_rlvr.json", run_rlvr_posthoc(preds, fresh, targets, cells))
        print(f"[posthoc] rlvr {time.time() - t0:.0f}s", flush=True)
    if args.part in ("all", "ab"):
        t0 = time.time()
        preds = pd.read_parquet(OUT / "holdout_predictions.parquet")
        sigma_nu = json.loads((OUT / "full_fit_params.json").read_text())["sigma"]["nu"]
        rp._json(OUT / "posthoc_ab_estimand.json", run_ab_estimand(cells, trials, preds, sigma_nu))
        print(f"[posthoc] ab {time.time() - t0:.0f}s", flush=True)
    if args.part in ("all", "bounds"):
        t0 = time.time()
        rp._json(OUT / "posthoc_bounds_fix.json", run_bounds_fix(args.workers, args.bounds_grid, args.bounds_reps))
        print(f"[posthoc] bounds {time.time() - t0:.0f}s", flush=True)
    print("[posthoc] done", flush=True)


if __name__ == "__main__":
    main()
