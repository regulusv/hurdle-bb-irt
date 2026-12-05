"""Holdout splits and evaluation targets for Phase 3.

Three protocols, all evaluated on raw trial outcomes truncated to the first
k = 5 trials (by `trial_idx`) of every held-out cell:

1. Leave-one-pair-out (LOPO) at K0 = 0 (cold start). For every non-bridge
   2-core edge (m, h), drop ALL cells of that pair from training, fit every
   model on the remaining cells, and predict the pair's cells.
2. LOPO at K0 = 2 (probed). Same held-out pair. The training set is the other
   pairs' cells plus 2-trial probe cells (trials 0 and 1) of the held-out pair.
   Predictions condition on each cell's own probe and target the k = 5 runs that
   include the probe (`mode="total"`); Pass@1 targets the 3 unseen runs.
3. Temporal split. Pairs are ordered by their earliest `started_at`. The oldest
   70% of pairs form the training set and the newest 30% are predicted cold
   (K0 = 0). Test pairs whose model or harness never appears in the training
   pairs cannot be scored by any model with per-model or per-harness effects;
   they are excluded and counted in the output.

No task, model, harness, pair, or hyperparameter value is ever estimated from a
held-out trial: every fold calls `fit()` from scratch on its own training frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd

K_TARGET = 5
KEYS = ["model_id", "harness_id", "task_id"]
CELL_COLS = KEYS + ["K_total", "K_clean", "S_sem"]


@dataclass
class Fold:
    name: str
    protocol: str  # "lopo" or "temporal"
    k0: int
    train: pd.DataFrame  # cells used for fit()
    query: pd.DataFrame  # target cells (KEYS + target / probe columns)


def select_canonical_trials(trials: pd.DataFrame, cells: pd.DataFrame) -> pd.DataFrame:
    """Keep one submission per (model, harness) pair, matching cells_tb2.

    Preferred rule: keep the trials whose submission_id equals the cell's
    submission_id (Phase 1 dedupe). Fallback when cells carry no
    submission_id: keep the submission whose per-task trial counts reproduce
    `cells_tb2.K_total` best (ties: latest started_at).
    """
    if "submission_id" not in trials.columns:
        return trials
    if "submission_id" in cells.columns:
        keep = cells[KEYS + ["submission_id"]].drop_duplicates()
        out = trials.merge(keep, on=KEYS + ["submission_id"], how="inner")
        return out.reset_index(drop=True)
    n_sub = trials.groupby(["model_id", "harness_id"])["submission_id"].nunique()
    if (n_sub <= 1).all():
        return trials
    keep = []
    ref = cells.set_index(KEYS)["K_total"]
    for (m, h), g in trials.groupby(["model_id", "harness_id"]):
        subs = g["submission_id"].unique()
        if len(subs) == 1:
            keep.append(g)
            continue
        best, best_score = None, None
        for s in subs:
            gs = g[g.submission_id == s]
            cnt = gs.groupby("task_id").size()
            idx = pd.MultiIndex.from_tuples([(m, h, t) for t in cnt.index], names=KEYS)
            r = ref.reindex(idx).to_numpy()
            score = (np.nansum(r == cnt.to_numpy()), str(gs["started_at"].max()))
            if best_score is None or score > best_score:
                best, best_score = gs, score
        keep.append(best)
    return pd.concat(keep, ignore_index=True)


def build_target_cells(trials: pd.DataFrame, k: int = K_TARGET, k0: int = 2) -> pd.DataFrame:
    """Per-cell targets from the first k trials (cells with < k trials dropped).

    Columns: KEYS, n_used, S5 (raw successes in k), K5_clean, S5_sem,
    probe counts K0_total, K0_clean, S0_sem (first k0 trials), remaining raw
    successes S_rem / K_rem, `cost_logged_all` (every used trial has a
    non-null cost_cents_logged), and unbiased raw targets.
    """
    t = trials.sort_values(KEYS + ["trial_idx"]).copy()
    t["_rank"] = t.groupby(KEYS).cumcount()
    t = t[t["_rank"] < k]
    t["_probe"] = t["_rank"] < k0
    t["_logged"] = t["cost_cents_logged"].notna() if "cost_cents_logged" in t else False
    t["_y"] = t["Y_raw"].astype(int)
    t["_z"] = t["Z_survive"].astype(int)
    g = t.groupby(KEYS)
    out = pd.DataFrame({
        "n_used": g.size(),
        "S5": g["_y"].sum(),
        "K5_clean": g["_z"].sum(),
        "cost_logged_all": g["_logged"].all(),
        "cost_usd_mean": g["cost_usd"].mean() if "cost_usd" in t else np.nan,
    })
    pr = t[t["_probe"]].groupby(KEYS)
    out["K0_total"] = pr.size()
    out["K0_clean"] = pr["_z"].sum()
    out["S0_sem"] = pr["_y"].sum()
    out = out.reset_index()
    out = out[out["n_used"] == k].copy()
    out["S5_sem"] = out["S5"]
    out["K_rem"] = k - out["K0_total"]
    out["S_rem"] = out["S5"] - out["S0_sem"]
    out["y_pass_pow_k"] = (out["S5"] == k).astype(float)
    out["y_pass_at_k"] = (out["S5"] >= 1).astype(float)
    out["y_wedge"] = out["y_pass_at_k"] - out["y_pass_pow_k"]
    out["y_pass_at_1"] = out["S5"] / k
    out["y_pass_at_1_rem"] = out["S_rem"] / out["K_rem"]
    return out.reset_index(drop=True)


def probe_cells(targets: pd.DataFrame) -> pd.DataFrame:
    """2-trial probe cells in the model input schema."""
    p = targets[KEYS + ["K0_total", "K0_clean", "S0_sem"]].copy()
    p = p.rename(columns={"K0_total": "K_total", "K0_clean": "K_clean", "S0_sem": "S_sem"})
    p["S_raw"] = p["S_sem"]
    return p


def lopo_pairs(cells: pd.DataFrame) -> List[Tuple[str, str]]:
    nb = cells[cells["is_non_bridge_2core"].astype(bool)]
    return sorted(set(zip(nb["model_id"], nb["harness_id"])))


def lopo_folds(cells: pd.DataFrame, targets: pd.DataFrame, k0_values=(0, 2)) -> Iterator[Fold]:
    base = cells[CELL_COLS].copy()
    for m, h in lopo_pairs(cells):
        in_pair = (base.model_id == m) & (base.harness_id == h)
        train = base[~in_pair]
        q = targets[(targets.model_id == m) & (targets.harness_id == h)].copy()
        if q.empty:
            continue
        for k0 in k0_values:
            tr = train if k0 == 0 else pd.concat([train, probe_cells(q)[CELL_COLS]], ignore_index=True)
            yield Fold(name=f"lopo|{m}|{h}|k0={k0}", protocol="lopo", k0=k0, train=tr.reset_index(drop=True), query=q)


def pair_start_times(cells: pd.DataFrame) -> pd.Series:
    st = pd.to_datetime(cells["started_at"], errors="coerce", utc=True, format="mixed")
    return st.groupby([cells["model_id"], cells["harness_id"]]).min().sort_values(kind="mergesort")


def temporal_split(cells: pd.DataFrame, train_frac: float = 0.7, mode: str = "strict"):
    """Return (train_pairs, test_pairs, excluded_pairs, cutoff).

    mode="strict": the oldest `train_frac` of dated pairs train, the rest are
        test, and test pairs with an unseen model or harness are excluded.
    mode="eligible": a pair is eligible when its model and its harness both
        appear in a strictly older pair. The newest (1 - train_frac) share of
        eligible pairs are the test set. Training uses every pair that started
        strictly before the oldest test pair, so training data always precede
        test data in time. Newer ineligible pairs are excluded from both sides.
    """
    times = pair_start_times(cells).dropna()
    pairs = list(times.index)
    if mode == "strict":
        n_train = int(round(train_frac * len(pairs)))
        train_pairs = pairs[:n_train]
        test_all = pairs[n_train:]
        cutoff = times.iloc[n_train - 1] if n_train > 0 else None
    elif mode == "eligible":
        elig = []
        for j, p in enumerate(pairs):
            older = [q for q in pairs[:j] if times[q] < times[p]]
            if any(q[0] == p[0] for q in older) and any(q[1] == p[1] for q in older):
                elig.append(p)
        n_test = int(np.ceil((1 - train_frac) * len(elig)))
        test_all = elig[len(elig) - n_test:] if n_test else []
        cutoff = min(times[p] for p in test_all) if test_all else None
        train_pairs = [p for p in pairs if cutoff is None or times[p] < cutoff]
    else:
        raise ValueError(mode)
    seen_m = {m for m, _ in train_pairs}
    seen_h = {h for _, h in train_pairs}
    test_pairs = [p for p in test_all if p[0] in seen_m and p[1] in seen_h]
    excluded = [p for p in pairs if p not in set(train_pairs) and p not in set(test_pairs)]
    return train_pairs, test_pairs, excluded, (str(cutoff) if cutoff is not None else None)


def temporal_fold(cells: pd.DataFrame, targets: pd.DataFrame, train_frac: float = 0.7,
                  mode: str = "strict") -> Tuple[Fold, Dict]:
    train_pairs, test_pairs, excluded, cutoff = temporal_split(cells, train_frac, mode)
    key = list(zip(cells.model_id, cells.harness_id))
    tr_set = set(train_pairs)
    tr_mask = pd.Series([p in tr_set for p in key], index=cells.index)
    train = cells.loc[tr_mask, CELL_COLS].reset_index(drop=True)
    tkey = list(zip(targets.model_id, targets.harness_id))
    te_set = set(test_pairs)
    q = targets[[p in te_set for p in tkey]].copy()
    n_undated = int(pair_start_times(cells).isna().sum())
    meta = {
        "mode": mode,
        "train_frac": train_frac,
        "n_pairs_dated": len(pair_start_times(cells).dropna()),
        "n_pairs_undated_excluded": n_undated,
        "n_train_pairs": len(train_pairs),
        "n_test_pairs_scored": len(test_pairs),
        "n_pairs_excluded_dated": len(excluded),
        "excluded_pairs": [list(p) for p in excluded],
        "train_cutoff_started_at": cutoff,
        "test_pairs": [list(p) for p in test_pairs],
    }
    return Fold(name=f"temporal_{mode}|k0=0", protocol=f"temporal_{mode}", k0=0, train=train, query=q), meta


def temporal_anchor_folds(
    cells: pd.DataFrame,
    targets: pd.DataFrame,
    train_frac: float = 0.7,
    anchor_frac: float = 0.2,
    k0_values=(0, 2),
    seed: int = 20261118,
) -> Tuple[List[Fold], Dict]:
    """Temporal 70/30 split with few-task calibration of new submissions.

    Pairs are ordered by earliest started_at (undated pairs are dropped from
    both sides). The oldest `train_frac` of dated pairs give full training
    cells. Every newer pair also contributes its cells on a fixed random
    `anchor_frac` subset of tasks (the calibration anchors). That lets every
    model fit parameters for models and harnesses that first appear after the
    cutoff. The query is each newer pair's non-anchor tasks. With k0 = 2 the
    query cells also give their 2-trial probes, as in LOPO.
    """
    times = pair_start_times(cells).dropna()
    pairs = list(times.index)
    n_train = int(round(train_frac * len(pairs)))
    train_pairs, test_pairs = pairs[:n_train], pairs[n_train:]
    tasks = sorted(cells["task_id"].unique())
    rng = np.random.default_rng(seed)
    n_anchor = int(round(anchor_frac * len(tasks)))
    anchors = sorted(rng.choice(tasks, size=n_anchor, replace=False).tolist())
    anchor_set = set(anchors)
    key = list(zip(cells.model_id, cells.harness_id))
    tr_set, te_set = set(train_pairs), set(test_pairs)
    in_tr = np.array([p in tr_set for p in key])
    in_te = np.array([p in te_set for p in key])
    is_anchor = cells["task_id"].isin(anchor_set).to_numpy()
    base = cells.loc[in_tr | (in_te & is_anchor), CELL_COLS].reset_index(drop=True)
    tkey = list(zip(targets.model_id, targets.harness_id))
    q = targets[np.array([p in te_set for p in tkey]) & ~targets["task_id"].isin(anchor_set).to_numpy()].copy()
    n_new_m = len({m for m, _ in test_pairs} - {m for m, _ in train_pairs})
    n_new_h = len({h for _, h in test_pairs} - {h for _, h in train_pairs})
    n_new_pairs = sum(1 for m, h in test_pairs
                      if m not in {a for a, _ in train_pairs} or h not in {b for _, b in train_pairs})
    meta = {
        "train_frac": train_frac, "anchor_frac": anchor_frac, "n_anchor_tasks": n_anchor,
        "anchor_tasks": anchors, "n_pairs_dated": len(pairs),
        "n_pairs_undated_excluded": int(pair_start_times(cells).isna().sum()),
        "n_train_pairs": len(train_pairs), "n_test_pairs": len(test_pairs),
        "n_test_pairs_with_new_model_or_harness": n_new_pairs,
        "n_new_models_after_cutoff": n_new_m, "n_new_harnesses_after_cutoff": n_new_h,
        "train_cutoff_started_at": str(times.iloc[n_train - 1]) if n_train else None,
        "test_pairs": [list(p) for p in test_pairs],
    }
    folds = []
    for k0 in k0_values:
        tr = base if k0 == 0 else pd.concat([base, probe_cells(q)[CELL_COLS]], ignore_index=True)
        folds.append(Fold(name=f"temporal_anchor|k0={k0}", protocol="temporal_anchor", k0=k0,
                          train=tr.reset_index(drop=True), query=q))
    return folds, meta


def assert_no_leakage(fold: Fold) -> None:
    """Held-out cells may enter training only as K0 probe cells."""
    q = fold.query[KEYS]
    merged = fold.train.merge(q.assign(_q=1), on=KEYS, how="left")
    hit = merged[merged["_q"] == 1]
    if fold.protocol == "temporal_anchor":
        if fold.k0 == 0:
            assert hit.empty, f"{fold.name}: query cell present in training"
        else:
            assert (hit["K_total"] <= fold.k0).all(), f"{fold.name}: more than K0 trials leaked"
        return
    qp = set(zip(fold.query.model_id, fold.query.harness_id))
    tr = fold.train[[p in qp for p in zip(fold.train.model_id, fold.train.harness_id)]]
    if fold.k0 == 0:
        assert tr.empty, f"{fold.name}: held-out pair present in training"
    else:
        assert (tr["K_total"] <= fold.k0).all(), f"{fold.name}: more than K0 trials leaked"
        merged = tr.merge(fold.query[KEYS + ["K0_total", "S0_sem"]], on=KEYS, how="left")
        assert (merged["K_total"] == merged["K0_total"]).all()
        assert (merged["S_sem"] == merged["S0_sem"]).all()


def temporal_anchor_folds_multi(
    cells: pd.DataFrame,
    targets: pd.DataFrame,
    n_draws: int = 20,
    base_seed: int = 20261118,
    train_frac: float = 0.7,
    anchor_frac: float = 0.2,
    k0_values=(0, 2),
) -> Tuple[List[Fold], List[Dict]]:
    """`temporal_anchor_folds` repeated over `n_draws` random anchor-task sets.

    Draw d uses seed `base_seed + d`, so draw 0 is exactly the shipped
    single-draw split. The query of each draw is the newer pairs' non-anchor
    tasks. With 18 anchor tasks per new pair this protocol is "18-task
    calibration" of a new submission, not a cold start: the anchors fit the
    new pair's u_mh and nu_mh. Fold names end in `|draw=d`.
    """
    folds: List[Fold] = []
    metas: List[Dict] = []
    for d in range(n_draws):
        fs, meta = temporal_anchor_folds(cells, targets, train_frac=train_frac,
                                         anchor_frac=anchor_frac, k0_values=k0_values,
                                         seed=base_seed + d)
        meta = dict(meta, draw=d, seed=base_seed + d)
        metas.append(meta)
        for f in fs:
            folds.append(Fold(name=f"{f.name}|draw={d}", protocol=f.protocol, k0=f.k0,
                              train=f.train, query=f.query))
    return folds, metas
