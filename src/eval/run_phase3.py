"""Phase 3 end-to-end runner: holdouts, bounds, cost design, figures, gates.

Usage (from the project root):
    .venv/bin/python -m src.eval.run_phase3 [--quick] [--workers N] [--stage all|holdout|post]

Writes every table to outputs/phase3/*.json and Figures 2-4 to
outputs/phase3/fig{2,3,4}_*.pdf. All randomness is seeded.
"""

from __future__ import annotations

import os

# One BLAS / OpenMP thread per process: the fold workers run in parallel, and
# nested multithreading oversubscribes the CPU. Must precede numpy / torch.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval import holdout_splits as hs  # noqa: E402
from src.eval import metrics as mt  # noqa: E402

OUT = Path(os.environ.get("HBI_OUT_DIR", ROOT / "outputs" / "phase3"))
DATA = Path(os.environ.get("HBI_DATA_DIR", ROOT / "data" / "processed"))
SEED = 20261118
N_BOOT = 10000  # paired two-way bootstrap replicates (Monte Carlo SE of p near 0.05 is about 0.002)
K = hs.K_TARGET
METRICS = {
    "pass_pow_k": ("pass_pow_k_raw", "y_pass_pow_k"),
    "pass_at_k": ("pass_at_k_raw", "y_pass_at_k"),
    "wedge": ("wedge_raw", "y_wedge"),
    "pass_at_1": ("p1_raw", None),  # target depends on K0
}
HURDLE = "HurdleBBIRT"
GATE3A_BASELINES = ("BinarizedBackboneScaffoldIRT", "ClampedBetaIRT")
GLMM = "HierarchicalBinomialGLMM"


def _json(path: Path, obj) -> None:
    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (pd.Timestamp,)):
            return str(o)
        raise TypeError(type(o))

    path.write_text(json.dumps(obj, indent=2, default=default, sort_keys=False) + "\n")


def model_registry(fast: bool = True) -> Dict[str, object]:
    """Name -> (class, kwargs). fast=True uses the documented fast
    presets (HurdleConfig.fast(), baselines.FAST_KWARGS) for the many holdout
    fits; the full-data fit uses the defaults."""
    from src.models import baselines as bl
    from src.models.hurdle_bb_irt import HurdleBetaBinomialIRT, HurdleConfig

    if fast and hasattr(HurdleConfig, "fast"):
        hcfg = HurdleConfig.fast()
    else:
        hcfg = HurdleConfig(eb_iters=8) if fast else HurdleConfig()
    reg = {HURDLE: (HurdleBetaBinomialIRT, {"config": hcfg})}
    fast_kw = getattr(bl, "FAST_KWARGS", {}) if fast else {}
    for name, cls in bl.BASELINES.items():
        reg[name] = (cls, dict(fast_kw.get(name, {})))
    return reg


# ---------------------------------------------------------------------------
# Holdout workers
# ---------------------------------------------------------------------------


def _worker(args):
    fold_name, protocol, k0, model_name, train, query = args
    import torch

    torch.set_num_threads(1)
    if not getattr(_worker, "_interop_set", False):
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        _worker._interop_set = True
    reg = model_registry(fast=True)
    cls, kw = reg[model_name]
    t0 = time.time()
    model = cls(**kw)
    model.fit(train)
    q = query[hs.KEYS].reset_index(drop=True)
    if k0 == 0:
        pred = model.predict(q, k=K)
    else:
        probe = query[["K0_total", "K0_clean", "S0_sem"]].reset_index(drop=True)
        pred = model.predict(q, k=K, probe=probe, mode="total")
    keep = [c for c in ("pass_pow_k_raw", "pass_at_k_raw", "wedge_raw", "p1_raw",
                        "pass_pow_k_sem", "pass_at_k_sem", "wedge_sem", "p1_sem", "mu_mean", "s_mean", "rho_sem")
            if c in pred.columns]
    out = pred[hs.KEYS + keep].copy()
    out["fold"] = fold_name
    out["protocol"] = protocol
    out["k0"] = k0
    out["model"] = model_name
    out["fit_seconds"] = time.time() - t0
    return out


def run_holdouts(cells, targets, workers: int, quick: bool) -> pd.DataFrame:
    reg = model_registry()
    folds = list(hs.lopo_folds(cells, targets))
    # The plain 70/30 pair split is reported but not scored: almost every
    # newer pair brings a model or harness that no older pair contains.
    tmeta = {}
    for mode in ("strict", "eligible"):
        _, meta = hs.temporal_fold(cells, targets, mode=mode)
        tmeta[mode] = meta
    tfolds, tmeta["anchor"] = hs.temporal_anchor_folds(cells, targets)
    if quick:
        folds = [f for f in folds if f.protocol == "lopo"][:4]
    folds += tfolds
    for f in folds:
        hs.assert_no_leakage(f)
    jobs = [(f.name, f.protocol, f.k0, m, f.train, f.query) for f in folds for m in reg]
    print(f"[phase3] {len(folds)} folds x {len(reg)} models = {len(jobs)} fits on {workers} workers", flush=True)
    t0 = time.time()
    res = []
    # Each fit peaks at 1-3 GB RSS (GLMM ~3 GB). Recycling workers bounds memory
    # growth; too many workers swap and the kernel's page compaction then
    # dominates (observed: 64% system CPU at 48 workers).
    import multiprocessing as mp

    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"), max_tasks_per_child=12) as ex:
        for j, r in enumerate(ex.map(_worker, jobs, chunksize=1)):
            res.append(r)
            if (j + 1) % 20 == 0:
                print(f"[phase3]   {j + 1}/{len(jobs)} fits done ({time.time() - t0:.0f}s)", flush=True)
    preds = pd.concat(res, ignore_index=True)
    _json(OUT / "temporal_split_meta.json", tmeta)
    return preds


# ---------------------------------------------------------------------------
# Holdout tables
# ---------------------------------------------------------------------------


def holdout_tables(preds: pd.DataFrame, targets: pd.DataFrame) -> Dict:
    tables = {}
    for (protocol, k0), g in preds.groupby(["protocol", "k0"]):
        models = sorted(g.model.unique(), key=lambda m: (m != HURDLE, m))
        ref = g[g.model == HURDLE][hs.KEYS + ["fold"]].reset_index(drop=True)
        tgt = ref.merge(targets, on=hs.KEYS, how="left")
        preds_by_model = {}
        for m in models:
            pm = ref.merge(g[g.model == m], on=hs.KEYS + ["fold"], how="left")
            preds_by_model[m] = {name: pm[col].to_numpy(float) for name, (col, _) in METRICS.items()}
        tdict = {name: tgt[tcol].to_numpy(float) for name, (_, tcol) in METRICS.items() if tcol}
        tdict["pass_at_1"] = (tgt["y_pass_at_1"] if k0 == 0 else tgt["y_pass_at_1_rem"]).to_numpy(float)
        finite = np.all([np.isfinite(preds_by_model[m][x]) for m in models for x in METRICS], axis=0)
        key = f"{protocol}_k0={k0}"
        tables[key] = {}
        for subset, mask in (("full", finite), ("cost_logged", finite & tgt["cost_logged_all"].to_numpy(bool))):
            pair_cl = (tgt["model_id"] + "|" + tgt["harness_id"]).to_numpy()
            tables[key][subset] = mt.summarize_predictions(
                preds_by_model, tdict, tgt["task_id"].to_numpy(), reference=HURDLE,
                metrics=list(METRICS), n_boot=N_BOOT, seed=SEED, mask=mask, clusters2=pair_cl,
            )
            tables[key][subset]["_meta"] = {
                "n_cells": int(mask.sum()),
                "n_pairs": int(tgt.loc[mask, ["model_id", "harness_id"]].drop_duplicates().shape[0]),
                "n_tasks": int(tgt.loc[mask, "task_id"].nunique()),
                "n_cells_dropped_nonfinite": int((~finite).sum()),
                "models": models,
            }
    return tables


def gate3a(tables: Dict) -> Dict:
    out = {"criterion": "Hurdle-BB-IRT RMSE < baseline on Pass^5 and wedge, p < 0.05 (one-sided paired two-way task x pair cluster bootstrap, 10000x), on every LOPO row (K0 = 0 and 2, full cost table)"}
    passes = []
    for key, t in tables.items():
        for subset in ("full", "cost_logged"):
            for metric in ("pass_pow_k", "wedge"):
                for b in GATE3A_BASELINES:
                    e = t[subset][metric].get(b)
                    if e is None:
                        continue
                    pr = e["paired_vs_reference"]
                    ok = pr["diff_a_minus_b"] < 0 and pr["p_value_one_sided"] < 0.05
                    out[f"{key}|{subset}|{metric}|vs_{b}"] = {
                        "hurdle_rmse": pr["rmse_a"], "baseline_rmse": pr["rmse_b"],
                        "p": pr["p_value_one_sided"], "pass": bool(ok)}
                    if subset == "full" and key.startswith("lopo"):
                        passes.append(ok)
    out["n_primary_rows"] = len(passes)
    out["n_primary_rows_pass"] = int(sum(passes))
    out["pass_primary_lopo_full"] = bool(passes) and all(passes)
    # Fallback trigger: Pass@1 tie with the Binomial GLMM.
    ties = {}
    for key, t in tables.items():
        e = t["full"]["pass_at_1"].get(GLMM)
        if e is None:
            continue
        pr = e["paired_vs_reference"]
        p_two = 2 * min(pr["p_value_one_sided"], 1 - pr["p_value_one_sided"])
        ties[key] = {"hurdle_rmse": pr["rmse_a"], "glmm_rmse": pr["rmse_b"],
                     "diff": pr["diff_a_minus_b"], "ci95": [pr["ci95_low"], pr["ci95_high"]],
                     "two_sided_p": min(1.0, p_two), "tie": bool(pr["ci95_low"] <= 0 <= pr["ci95_high"])}
    out["pass_at_1_vs_glmm"] = ties
    return out


# ---------------------------------------------------------------------------
# Full-data fit (Figure 3, cost allocator inputs)
# ---------------------------------------------------------------------------


def full_fit(cells: pd.DataFrame):
    from src.models.hurdle_bb_irt import HurdleBetaBinomialIRT

    model = HurdleBetaBinomialIRT(seed=SEED).fit(cells[hs.CELL_COLS])
    p = model.get_params()
    x1s, x2s = model.sample_posterior(400, seed=SEED)
    th, ka, al = [], [], []
    for t in range(len(x1s)):
        eff = model.effects(x1s[t], x2s[t])
        th.append(eff["theta"].detach().numpy())
        ka.append(eff["kappa"].detach().numpy())
        al.append(eff["alpha"].detach().numpy())
    th, ka, al = np.stack(th), np.stack(ka), np.stack(al)
    per_model = []
    for j, m in enumerate(model.model_ids):
        per_model.append({
            "model_id": m, "theta": float(p["theta"][m]), "theta_sd": float(th[:, j].std()),
            "kappa": float(p["kappa"][m]), "kappa_sd": float(ka[:, j].std()),
            "alpha": float(p["alpha"][m]), "alpha_sd": float(al[:, j].std()),
            "n_cells": int((cells.model_id == m).sum()),
        })
    harness = [{"harness_id": h, "eta": float(p["eta"][h]), "zeta": float(p["zeta"][h]), "beta": float(p["beta"][h])}
               for h in model.harness_ids]
    from scipy.stats import kendalltau, spearmanr

    th_v = np.array([r["theta"] for r in per_model])
    ka_v = np.array([r["kappa"] for r in per_model])
    tau, tau_p = kendalltau(th_v, ka_v)
    rho_s, rho_p = spearmanr(th_v, ka_v)
    gb, gb_p = spearmanr(p["gamma"].reindex(model.task_ids).to_numpy(), p["b"].reindex(model.task_ids).to_numpy())
    summary = {
        "gamma_b_spearman": float(gb), "gamma_b_spearman_p": float(gb_p),
        "sigma": p["sigma"], "c_s": p["c_s"], "rho0": p["rho0"],
        "theta_kappa_kendall_tau": float(tau), "theta_kappa_kendall_p": float(tau_p),
        "theta_kappa_spearman": float(rho_s), "theta_kappa_spearman_p": float(rho_p),
        "n_models": len(per_model), "n_harnesses": len(harness), "n_tasks": len(model.task_ids),
        "n_pairs": len(model.pair_ids), "n_cells": int(len(cells)),
        "per_model": per_model, "per_harness": harness,
    }
    return model, summary


# ---------------------------------------------------------------------------
# Cost allocator, rank fidelity, RLVR wedge
# ---------------------------------------------------------------------------


def cost_inputs(trials: pd.DataFrame) -> pd.DataFrame:
    """Per-cell USD per surviving trial and per-task USD per aborted trial."""
    t = trials.copy()
    ok = t[t.Z_survive == 1].groupby(hs.KEYS)["cost_usd"].mean().rename("c_ok")
    allc = t.groupby(hs.KEYS)["cost_usd"].mean().rename("c_all")
    ab_task = t[t.Z_survive == 0].groupby("task_id")["cost_usd"].mean().rename("c_abort_task")
    ok_task = t[t.Z_survive == 1].groupby("task_id")["cost_usd"].mean().rename("c_ok_task")
    df = pd.concat([ok, allc], axis=1).reset_index()
    df = df.merge(ab_task, on="task_id", how="left").merge(ok_task, on="task_id", how="left")
    df["c_ok"] = df["c_ok"].fillna(df["c_ok_task"]).fillna(df["c_all"])
    df["c_abort"] = df["c_abort_task"].fillna(df["c_ok"])
    return df[hs.KEYS + ["c_ok", "c_abort"]]


def _anchor_table(preds: pd.DataFrame, model, cells: pd.DataFrame) -> pd.DataFrame:
    """Per-cell (s, mu, rho) of every anchor pair, estimated out of sample.

    Preferred source: the Hurdle-BB-IRT LOPO K0=2 predictions, which see only
    the anchor's first two trials per task plus all other pairs (a team that
    probed checkpoint A twice per task). Fallback: the full-data fit.
    """
    h = preds[(preds.model == HURDLE) & (preds.protocol == "lopo") & (preds.k0 == 2)]
    if len(h) and "rho_sem" in h.columns and h["rho_sem"].notna().all():
        out = h[hs.KEYS + ["s_mean", "mu_mean", "rho_sem"]].copy()
        out["param_source"] = "lopo_k0=2 out-of-sample"
        return out
    core = cells[hs.KEYS]
    pr = model.predict(core, k=1, integrate_pair_effect=False)
    out = pr[hs.KEYS + ["s_mean", "mu_mean", "rho_sem"]].copy()
    out["param_source"] = "full-data fit (in-sample)"
    return out


def _anchor_params(anchors, cin, m, h, tasks):
    from src.design import cost_allocator as ca

    q = pd.DataFrame({"model_id": m, "harness_id": h, "task_id": tasks})
    a = q.merge(anchors, on=hs.KEYS, how="left").merge(cin, on=hs.KEYS, how="left")
    if a[["s_mean", "mu_mean", "rho_sem", "c_ok", "c_abort"]].isna().any().any():
        return None
    return ca.TaskParams(a["s_mean"].to_numpy(), a["mu_mean"].to_numpy(), a["rho_sem"].to_numpy(),
                         a["c_ok"].to_numpy(), a["c_abort"].to_numpy())


def _opt_job(args):
    from src.design import cost_allocator as ca

    tp, design, sigma_xi, retry_options = args
    return ca.optimize_design(tp, delta=0.05, target_power=0.80, retry_options=retry_options,
                              sigma_xi=sigma_xi, design=design)


ALLOC_WORKERS = 1


def _allocate(anchors, cin, pairs, tasks, design, sigma_xi, retry_options=(False,)):
    rows, details = [], {}
    tps = [(m, h, _anchor_params(anchors, cin, m, h, tasks)) for (m, h) in pairs]
    tps = [(m, h, tp) for m, h, tp in tps if tp is not None]
    jobs = [(tp, design, sigma_xi, tuple(retry_options)) for _, _, tp in tps]
    if ALLOC_WORKERS > 1:
        with ProcessPoolExecutor(max_workers=ALLOC_WORKERS) as ex:
            results = list(ex.map(_opt_job, jobs, chunksize=2))
    else:
        results = [_opt_job(j) for j in jobs]
    for (m, h, tp), res in zip(tps, results):
        b, ref = res["best"], res["reference"]
        rows.append({
            "model_id": m, "harness_id": h,
            "power_89x5": res["reference_89x5"]["power"], "cost_89x5": res["reference_89x5"]["cost_usd"],
            "ref_k": None if ref is None else ref["k"], "ref_cost": None if ref is None else ref["cost_usd"],
            "best_tasks": None if b is None else b["n_tasks"], "best_k": None if b is None else b["k"],
            "best_retry": None if b is None else b["retry"], "best_cost": None if b is None else b["cost_usd"],
            "best_power": None if b is None else b["power"], "saving_frac": res["saving_frac"],
            "saving_vs_89x5_cost": res["saving_vs_89x5_cost"],
            "mean_s": float(tp.s.mean()), "mean_mu": float(tp.mu.mean()), "mean_rho": float(tp.rho.mean()),
        })
        details[f"{m}|{h}"] = {k: v for k, v in res.items() if k != "frontier"}
    return pd.DataFrame(rows), details


def _summ(df):
    sv = df["saving_frac"].dropna()
    s5 = df["saving_vs_89x5_cost"].dropna()
    return {
        "n_anchor_pairs": int(len(df)),
        "n_anchors_feasible": int(df["best_cost"].notna().sum()),
        "n_anchors_with_reference": int(df["ref_cost"].notna().sum()),
        "median_saving_frac": float(sv.median()) if len(sv) else None,
        "iqr_saving_frac": [float(sv.quantile(0.25)), float(sv.quantile(0.75))] if len(sv) else None,
        "frac_anchors_saving_ge_30pct": float((sv >= 0.30).mean()) if len(sv) else None,
        "median_saving_vs_89x5_cost": float(s5.median()) if len(s5) else None,
        "frac_anchors_89x5_reaches_80pct_power": float((df["power_89x5"] >= 0.8).mean()),
        "median_power_89x5": float(df["power_89x5"].median()),
        "frac_best_uses_retry": float(df["best_retry"].dropna().astype(float).mean()) if df["best_retry"].notna().any() else None,
        "median_best_k": float(df["best_k"].median()) if df["best_k"].notna().any() else None,
        "median_best_tasks": float(df["best_tasks"].median()) if df["best_tasks"].notna().any() else None,
        "median_ref_k": float(df["ref_k"].dropna().median()) if df["ref_k"].notna().any() else None,
        "median_cost_89x5": float(df["cost_89x5"].median()),
        "median_best_cost": float(df["best_cost"].median()) if df["best_cost"].notna().any() else None,
    }


def run_cost_allocator(model, cells, trials, preds) -> Dict:
    """A/B design study with two estimands and an interaction sensitivity grid.

    random:   random task subsets + paired t-test; estimand = benchmark mean gain.
    targeted: info-per-dollar subset + conditional z-test; estimand = gain on
              the selected tasks (valid test of 'no change on these tasks').
    sigma_xi: task-by-checkpoint interaction SD on the logit scale. The
              primary value is the fitted model-by-harness SD sigma_nu.
    Anchor parameters are out of sample (LOPO K0=2) when available.
    """
    from src.design import cost_allocator as ca

    cin = cost_inputs(trials)
    core = cells[cells.in_2core.astype(bool)]
    pairs = sorted(set(zip(core.model_id, core.harness_id)))
    tasks = sorted(cells.task_id.unique())
    anchors = _anchor_table(preds, model, cells)
    sigma_nu = float(model.sigma["nu"])
    grid = {}
    per_anchor = {}
    details_primary = None
    for design in ("random", "targeted"):
        for label, sx in (("0", 0.0), ("sigma_nu", sigma_nu), ("1", 1.0)):
            df, det = _allocate(anchors, cin, pairs, tasks, design, sx)
            key = f"{design}|sigma_xi={label}"
            grid[key] = {"sigma_xi": sx, **_summ(df)}
            per_anchor[key] = df.to_dict(orient="records")
            if design == "random" and label == "sigma_nu":
                details_primary, df_primary = det, df
            if design == "targeted" and label == "sigma_nu":
                details_targeted, df_targeted = det, df
    df_r, _ = _allocate(anchors, cin, pairs, tasks, "targeted", sigma_nu, retry_options=(False, True))
    grid["targeted_with_retry|sigma_xi=sigma_nu"] = {"sigma_xi": sigma_nu, **_summ(df_r)}
    # Monte Carlo check of the analytic formulas (same model; algebra check only).
    mc = {}
    for name, det, dfx, design in (("random", details_primary, df_primary, "random"),
                                   ("targeted", details_targeted, df_targeted, "targeted")):
        ok = dfx.dropna(subset=["best_cost"])
        if ok.empty:
            continue
        sv = ok["saving_frac"].fillna(ok["saving_vs_89x5_cost"])
        row = ok.iloc[(sv - sv.median()).abs().argsort().iloc[0]]
        key = f"{row.model_id}|{row.harness_id}"
        tp = _anchor_params(anchors, cin, row.model_id, row.harness_id, tasks)
        d = det[key]
        b = d["best"]
        if design == "targeted":
            idx = ca.task_order(tp, "info_per_dollar", d["logit_shift"], b["retry"], sigma_xi=sigma_nu)[: b["n_tasks"]]
        else:
            idx = np.arange(b["n_tasks"])
        mc[name] = {
            "anchor": key, "analytic_best": b["power"],
            "mc_best": ca.simulate_power(tp, idx, b["k"], b["retry"], d["logit_shift"], n_sim=4000, seed=SEED,
                                         sigma_xi=sigma_nu, design=design),
            "analytic_89x5": d["reference_89x5"]["power"],
            "mc_89x5": ca.simulate_power(tp, np.arange(tp.n), 5, False, d["logit_shift"], n_sim=4000, seed=SEED,
                                         sigma_xi=sigma_nu, design=design),
            "best": b, "reference_89x5": d["reference_89x5"], "reference": d["reference"], "n_sim": 4000,
        }
        cache = {}
        if design == "targeted":
            mc[name]["curve_all_tasks_vary_k"] = [dict(k=k, **ca.design_power(tp, np.arange(tp.n), k, False, d["logit_shift"], 0.05, cache, sigma_nu)) for k in range(1, 21)]
            order = ca.task_order(tp, "info_per_dollar", d["logit_shift"], b["retry"], sigma_xi=sigma_nu)
            mc[name]["curve_subset_vary_tasks"] = [dict(n_tasks=n, **ca.design_power(tp, order[:n], b["k"], b["retry"], d["logit_shift"], 0.05, cache, sigma_nu)) for n in range(3, tp.n + 1)]
        else:
            mc[name]["curve_all_tasks_vary_k"] = [dict(k=k, **ca.design_power_random(tp, tp.n, k, False, d["logit_shift"], 0.05, cache, sigma_nu)) for k in range(1, 21)]
            mc[name]["curve_subset_vary_tasks"] = [dict(n_tasks=n, **ca.design_power_random(tp, n, b["k"], b["retry"], d["logit_shift"], 0.05, cache, sigma_nu)) for n in range(3, tp.n + 1)]
    return {
        "criterion": "min-dollar (I, K) design at 80% power for a 5-point benchmark-wide raw Pass@1 gain; saving vs the cheapest all-task design that reaches 80% power (89x5 when it does)",
        "param_source": str(anchors["param_source"].iloc[0]),
        "sigma_nu_fitted": sigma_nu,
        "primary": "random|sigma_xi=sigma_nu",
        "grid": grid,
        "mc_power_check": mc,
        "per_anchor": per_anchor,
    }


def run_empirical_ab(cells, trials, preds, model, max_pairs: int = 60) -> Dict:
    """Model-free check of the A/B planner on real agent pairs.

    We take real 2-core agent pairs whose full-data Pass@1 differs by 3 to 7
    points, bootstrap reruns of each design (I tasks, K trials, both agents),
    and measure the empirical power of a paired t-test. The planner's analytic
    power for the same design (random-subset formula, out-of-sample anchor
    parameters for the weaker agent A, the observed gap as delta, sigma_xi =
    fitted sigma_nu) is compared with the empirical power.
    """
    from src.design import cost_allocator as ca

    cin = cost_inputs(trials)
    anchors = _anchor_table(preds, model, cells)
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
    sigma_nu = float(model.sigma["nu"])
    rows, calib = [], []
    for (a, b) in pick:
        if p1[a] > p1[b]:
            a, b = b, a  # A is the weaker agent
        emp = ca.empirical_ab_power(ycube[a], ycube[b], costs[a], costs[b], designs, n_rep=300, seed=SEED)
        tp = _anchor_params(anchors, cin, a[0], a[1], tasks)
        gap = p1[b] - p1[a]
        if tp is not None:
            sh = ca.shift_for_delta(tp, gap, sigma_nu)
            cache = {}
            for e in emp:
                an = ca.design_power_random(tp, e["n_tasks"], e["k"], False, sh, 0.05, cache, sigma_nu)["power"]
                calib.append({"pair": f"{a[0]}|{a[1]} vs {b[0]}|{b[1]}", "n_tasks": e["n_tasks"], "k": e["k"],
                              "empirical": e["power"], "analytic": an})
        ref = next(e for e in emp if e["n_tasks"] == len(tasks) and e["k"] == 5)
        ok = [e for e in emp if e["power"] >= 0.8]
        best = min(ok, key=lambda e: e["cost_usd"]) if ok else None
        rows.append({"A": f"{a[0]}|{a[1]}", "B": f"{b[0]}|{b[1]}", "gap": gap,
                     "power_89x5": ref["power"], "cost_89x5": ref["cost_usd"],
                     "best": best, "saving_vs_89x5": None if (best is None or ref["power"] < 0.8) else 1 - best["cost_usd"] / ref["cost_usd"]})
    cal = pd.DataFrame(calib)
    df = pd.DataFrame(rows)
    sv = df["saving_vs_89x5"].dropna()
    return {
        "criterion": "bootstrap power of a paired t-test on real agent pairs with a 3-7 point Pass@1 gap",
        "n_pairs": int(len(df)), "n_candidate_pairs": int(len(cand)), "designs": designs, "n_rep": 300,
        "frac_pairs_89x5_power_ge_80": float((df["power_89x5"] >= 0.8).mean()),
        "median_power_89x5": float(df["power_89x5"].median()),
        "n_pairs_with_saving": int(len(sv)),
        "median_saving_vs_89x5": float(sv.median()) if len(sv) else None,
        "calibration": {
            "n_points": int(len(cal)),
            "mean_abs_error": float((cal.analytic - cal.empirical).abs().mean()) if len(cal) else None,
            "mean_signed_error": float((cal.analytic - cal.empirical).mean()) if len(cal) else None,
            "corr": float(np.corrcoef(cal.analytic, cal.empirical)[0, 1]) if len(cal) > 2 else None,
            "mae_89x5": float((cal[(cal.n_tasks == len(tasks)) & (cal.k == 5)].eval("analytic - empirical")).abs().mean()) if len(cal) else None,
        },
        "per_pair": rows,
        "calibration_points": calib,
    }


def run_rank_fidelity(cells, trials, targets, workers_unused=None) -> Dict:
    """Kendall-tau designs: calibrate on oldest 70% pairs, evaluate newest 30%."""
    from src.design import cost_allocator as ca
    from src.models.hurdle_bb_irt import HurdleBetaBinomialIRT, HurdleConfig

    # Strict 70/30 by pair start time. Evaluation pairs need no fitted
    # parameters, so new models and harnesses stay in the evaluation set.
    times = hs.pair_start_times(cells).dropna()
    all_pairs = list(times.index)
    n_train = int(round(0.7 * len(all_pairs)))
    train_pairs, test_pairs = all_pairs[:n_train], all_pairs[n_train:]
    tasks = sorted(targets.task_id.unique())
    tp_set = set(test_pairs)
    tt = targets[[p in tp_set for p in zip(targets.model_id, targets.harness_id)]]
    # Keep test pairs with complete 5-trial cells on every task.
    cnt = tt.groupby(["model_id", "harness_id"]).size()
    full_pairs = [p for p in test_pairs if cnt.get(p, 0) == len(tasks)]
    trn = cells[[p in set(train_pairs) for p in zip(cells.model_id, cells.harness_id)]]
    # Historical (calibration) pass rate per task for the Ndzomga filter.
    hist = trn.groupby("task_id").apply(lambda g: g.S_sem.sum() / g.K_total.sum(), include_groups=False)
    nd_tasks = [t for t in tasks if 0.30 <= hist.get(t, np.nan) <= 0.70]
    # IRT information per dollar from a calibration-only Hurdle fit.
    cal = HurdleBetaBinomialIRT(config=HurdleConfig(eb_iters=8), seed=SEED).fit(trn[hs.CELL_COLS])
    cp = list(sorted(set(zip(trn.model_id, trn.harness_id))))
    q = pd.DataFrame([(m, h, t) for (m, h) in cp for t in tasks], columns=hs.KEYS)
    pr = cal.predict(q, k=1, integrate_pair_effect=False)
    a = cal.get_params()["a"]
    pr["info"] = (a.reindex(pr.task_id).to_numpy() ** 2) * pr["p1_raw"] * (1 - pr["p1_raw"])
    info = pr.groupby("task_id")["info"].mean()
    tcost = trials[[p in set(train_pairs) for p in zip(trials.model_id, trials.harness_id)]].groupby("task_id")["cost_usd"].mean()
    ipd = (info / tcost.reindex(info.index)).sort_values(ascending=False)
    orders = {
        "random": np.array(tasks),
        "ndzomga_30_70": np.array(sorted(nd_tasks, key=lambda t: abs(hist[t] - 0.5))),
        "irt_info_per_dollar": np.array(list(ipd.index)),
    }
    t5 = trials.sort_values(hs.KEYS + ["trial_idx"]).copy()
    t5["rank"] = t5.groupby(hs.KEYS).cumcount()
    t5 = t5[t5["rank"] < 5][hs.KEYS + ["rank", "Y_raw"]]
    cost_cell = targets[hs.KEYS + ["cost_usd_mean"]]
    i_grid = sorted(set([10, 15, 20, 25, 30, 40, 50, 60, 70, 80, len(tasks)] + ([len(nd_tasks)] if nd_tasks else [])))
    i_grid = [i for i in i_grid if i <= len(tasks)]
    res = {}
    for rule, order in orders.items():
        grid = [i for i in i_grid if rule != "ndzomga_30_70" or i <= len(order)]
        if not grid:
            continue
        r = ca.rank_fidelity_designs(t5, cost_cell, {rule: order}, tasks, full_pairs, grid, n_rep=30, seed=SEED)
        res[rule] = r
    best = {rule: r["best"][rule] for rule, r in res.items()}
    full_cost = next(iter(res.values()))["full_cost_usd"] if res else None
    savings = {rule: (None if b is None else 1 - b["cost_usd"] / full_cost) for rule, b in best.items()}
    return {
        "criterion": "cheapest (I, K) with mean Kendall tau >= 0.90 vs the full 89x5 leaderboard on held-out newest pairs",
        "n_calibration_pairs": len(train_pairs), "n_eval_pairs": len(full_pairs),
        "n_ndzomga_tasks": len(nd_tasks), "full_cost_usd": full_cost,
        "best": best, "saving_frac": savings,
        "grids": {rule: r["grid"] for rule, r in res.items()},
    }


def run_rlvr(preds: pd.DataFrame, targets: pd.DataFrame, cells: pd.DataFrame) -> Dict:
    """Realized mixed-group rate of tasks chosen by wedge vs 30-70% filters.

    Pre-registered version, kept as shipped. At K0=2 it ranks the G=3 fresh
    groups by the stored mode="total" k=5 wedge, which does not match the
    group. The post hoc fix (fresh k=3 wedge, raw and semantic wedges, and
    per-model "p1 closest to 50%" selectors) is
    src.eval.posthoc_revision.run_rlvr_posthoc -> posthoc_rlvr.json.
    """
    from src.design import cost_allocator as ca

    out = {}
    h = preds[preds.model == HURDLE]
    for k0, g in h[h.protocol == "lopo"].groupby("k0"):
        g = g.merge(targets, on=hs.KEYS, how="left")
        rows = []
        for (m, hh), gp in g.groupby(["model_id", "harness_id"]):
            # Historical task pass rate from all OTHER pairs (no held-out data).
            other = cells[~((cells.model_id == m) & (cells.harness_id == hh))]
            hist = other.groupby("task_id").apply(lambda x: x.S_sem.sum() / x.K_total.sum(), include_groups=False)
            hist_v = hist.reindex(gp.task_id).to_numpy()
            if k0 == 0:
                succ, tr = gp["S5"].to_numpy(), np.full(len(gp), K)
                clean = gp["K5_clean"].to_numpy()
                p_emp = None
            else:
                succ, tr = gp["S_rem"].to_numpy(), gp["K_rem"].to_numpy()
                clean = (gp["K5_clean"] - gp["K0_clean"]).to_numpy()
                p_emp = (gp["S0_sem"] / gp["K0_total"]).to_numpy()
            realized = ca.mixed_group_rate(succ, tr)
            # Semantic mixing: successes and failures among SURVIVING trials
            # (0 when fewer than two trials survive: no usable semantic group).
            realized_sem = np.where(clean >= 2, ca.mixed_group_rate(succ, np.maximum(clean, 1)), 0.0)
            nd_mask = ca.ndzomga_filter(hist_v)
            n_sel = int(nd_mask.sum())
            if n_sel == 0:
                continue
            sel = {
                "ndzomga_hist_30_70": nd_mask,
                "ndzomga_model_p1_30_70": ca.top_n_mask(-np.abs(gp["p1_raw"].to_numpy() - 0.5), n_sel),
                "ndzomga_model_psem_30_70": ca.top_n_mask(-np.abs(gp["p1_sem"].to_numpy() - 0.5), n_sel),
                "wedge_sem_hurdle": ca.top_n_mask(gp["wedge_sem"].to_numpy(), n_sel),
                "wedge_raw_hurdle": ca.top_n_mask(gp["wedge_raw"].to_numpy(), n_sel),
            }
            if p_emp is not None:
                # Empirical probe pass rate in [0.3, 0.7] (only 1/2 qualifies at K0=2),
                # topped up / trimmed to n_sel by closeness to 0.5 with hist tie-break.
                score = -np.abs(p_emp - 0.5) - 1e-3 * np.abs(hist_v - 0.5)
                sel["ndzomga_probe_30_70"] = ca.top_n_mask(score, n_sel)
            row = {"model_id": m, "harness_id": hh, "n_selected": n_sel, "n_tasks": len(gp),
                   "all_tasks": float(realized.mean()), "sem__all_tasks": float(realized_sem.mean())}
            for name, mask in sel.items():
                row[name] = float(realized[mask].mean())
                row["sem__" + name] = float(realized_sem[mask].mean())
            rows.append(row)
        df = pd.DataFrame(rows)
        sel_cols = [c for c in df.columns if c.startswith(("ndzomga", "wedge"))] + ["all_tasks"]
        summ = {c: float(df[c].mean()) for c in sel_cols}
        summ_sem = {c: float(df["sem__" + c].mean()) for c in sel_cols}
        rng = np.random.default_rng(SEED)
        boot, boot_sem = {}, {}
        for c in sel_cols:
            if c == "wedge_sem_hurdle":
                continue
            for tgt, pre in ((boot, ""), (boot_sem, "sem__")):
                d = (df[pre + "wedge_sem_hurdle"] - df[pre + c]).to_numpy()
                bs = np.array([rng.choice(d, size=len(d), replace=True).mean() for _ in range(1000)])
                tgt[c] = {"mean_diff_wedge_minus": float(d.mean()),
                          "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
                          "p_one_sided": float((1 + np.sum(bs <= 0)) / 1001)}
        out[f"lopo_k0={k0}"] = {"n_pairs": int(len(df)), "group_size": K if k0 == 0 else K - 2,
                                "mean_mixed_rate": summ, "paired_bootstrap_over_pairs": boot,
                                "mean_mixed_rate_semantic": summ_sem, "paired_bootstrap_over_pairs_semantic": boot_sem,
                                "per_pair": rows}
    return out


def run_bounds(quick: bool, workers: int = 0) -> Dict:
    from src.eval.stratified_bounds import run_bound_experiment

    mb = pd.read_parquet(DATA / "monkey_business_counts.parquet")
    group_col = None
    for c in ("dataset", "split", "benchmark", "group"):
        if c in mb.columns:
            group_col = c
            break
    res = run_bound_experiment(mb, n=4, k=64, n_reps=10 if quick else 100, n_strata=4,
                               alpha=0.05, seed=SEED, grid_size=401 if quick else 801, group_col=group_col,
                               workers=workers)
    fs, ide = res["finite_sample"], res["identification_exact"]
    res["gate3c"] = {
        "criterion": "IRT-stratified Pass@64 bounds narrow mean width by >= 20% with empirical coverage >= 95%",
        "finite_sample_width_reduction": fs["width_reduction_frac"], "finite_sample_strat_coverage": fs["strat_coverage"],
        "finite_sample_pass": bool(fs["width_reduction_frac"] >= 0.20 and fs["strat_coverage"] >= 0.95),
        "identification_width_reduction": ide["width_reduction_frac"],
        "identification_pass": bool(ide["width_reduction_frac"] >= 0.20),
    }
    return res


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=min(48, os.cpu_count() or 4))
    ap.add_argument("--stage", default="all", choices=["all", "holdout", "post", "figures"])
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)
    cells_all = pd.read_parquet(DATA / "cells_tb2.parquet")
    # Analysis panel = the bipartite 2-core (Gate 1B). Every model and harness
    # in it has degree >= 2, so each LOPO fold keeps the pair's model and
    # harness identified from other pairs.
    cells = cells_all[cells_all["in_2core"].astype(bool)].reset_index(drop=True)
    trials = pd.read_parquet(DATA / "trials_tb2.parquet")
    trials = hs.select_canonical_trials(trials, cells)
    targets = hs.build_target_cells(trials, k=K, k0=2)
    pred_path = OUT / "holdout_predictions.parquet"
    if args.stage in ("all", "holdout"):
        preds = run_holdouts(cells, targets, args.workers, args.quick)
        preds.to_parquet(pred_path, index=False)
    if args.stage in ("all", "post"):
        preds = pd.read_parquet(pred_path)
        t0 = time.time()
        tables = holdout_tables(preds, targets)
        _json(OUT / "holdout_rmse_tables.json", tables)
        g3a = gate3a(tables)
        _json(OUT / "gate3a_holdout.json", g3a)
        print(f"[phase3] holdout tables {time.time() - t0:.0f}s", flush=True)
        t0 = time.time()
        model, fsum = full_fit(cells)
        print(f"[phase3] full fit {time.time() - t0:.0f}s", flush=True)
        _json(OUT / "full_fit_params.json", fsum)
        global ALLOC_WORKERS
        ALLOC_WORKERS = args.workers
        cost = run_cost_allocator(model, cells, trials, preds)
        cost["empirical_validation"] = run_empirical_ab(cells, trials, preds, model)
        _json(OUT / "cost_allocator_ab.json", cost)
        print(f"[phase3] cost allocator done {time.time() - t0:.0f}s", flush=True)
        rank = run_rank_fidelity(cells, trials, targets)
        print(f"[phase3] rank fidelity done {time.time() - t0:.0f}s", flush=True)
        _json(OUT / "rank_fidelity_tau.json", rank)
        rl = run_rlvr(preds, targets, cells)
        _json(OUT / "rlvr_wedge_selection.json", rl)
        bounds = run_bounds(args.quick, workers=args.workers)
        print(f"[phase3] bounds done {time.time() - t0:.0f}s", flush=True)
        _json(OUT / "stratified_bounds.json", bounds)
        best_tau_saving = max([v for v in rank["saving_frac"].values() if v is not None], default=None)
        g3b = {
            "criterion": "design saves >= 30% vs 89x5 at 80% A/B power (5-point delta, estimand-preserving random-subset design) OR at Kendall tau >= 0.90",
            "note_tau": "random task order saves almost as much as IRT selection; the tau saving comes from fewer trials per task",
            "ab_power_median_saving_primary_random": cost["grid"][cost["primary"]]["median_saving_frac"],
            "ab_power_median_saving_targeted": cost["grid"]["targeted|sigma_xi=sigma_nu"]["median_saving_frac"],
            "tau_best_saving": best_tau_saving,
            "tau_saving_by_rule": rank["saving_frac"],
            "pass_ab": bool(cost["grid"][cost["primary"]]["median_saving_frac"] is not None
                            and cost["grid"][cost["primary"]]["median_saving_frac"] >= 0.30),
            "pass_tau": bool(best_tau_saving is not None and best_tau_saving >= 0.30),
        }
        g3b["pass"] = g3b["pass_ab"] or g3b["pass_tau"]
        gates = {"gate3a": {"pass": g3a["pass_primary_lopo_full"]}, "gate3b": g3b, "gate3c": bounds["gate3c"],
                 "quick_mode": bool(args.quick)}
        _json(OUT / "phase3_gates.json", gates)
    if args.stage in ("all", "post", "figures"):
        from src.eval import figures

        figures.make_all(OUT)
    print("[phase3] done", flush=True)


if __name__ == "__main__":
    main()
