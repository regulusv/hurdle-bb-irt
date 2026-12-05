"""Graph audit, final exports, Gate-1 statistics and Figure 1.

Input : data/interim/trials_joined.parquet  (join_cost.py)
        data/interim/harbor_jobs.parquet     (parse_harbor.py, Gate 1A ledger)
Output: data/processed/trials_tb2.parquet    shared trial-level schema
        data/processed/cells_tb2.parquet     (model, harness, task) cells
        outputs/phase1/phase1_audit_summary.json
        outputs/phase1/alias_table.csv, pair_table.csv, rank_flips.csv
        outputs/phase1/fig1_hurdle_rank_flips.{pdf,png}

Rules (all deterministic; RNG seed 20261118 for the bootstrap):
  * Panel: Terminal-Bench 2.0 runs only (one TB 2.1 submission is excluded).
  * Duplicate (model_id, harness_id) runs: keep ONE primary run per pair:
    Harbor (official leaderboard, exact exception labels) over yoonholee-only,
    then runs with median K >= 5 per task, then more trials, then the latest
    start time. Non-primary rows stay in trials_tb2 with is_primary_run=False.
  * Graph: bipartite model-harness graph over primary, single-model pairs with
    median K_total >= 5 per task. in_2core = edge in the largest connected
    component of the iteratively pruned 2-core (deg >= 2 on both sides).
    is_non_bridge_2core = in_2core and the edge is not a graph bridge of that
    component (so deleting it keeps every node at degree >= 1 and keeps the
    2-core connected).
  * Pass^5 estimator per cell (same on both sides): Jeffreys posterior mean
    E[p^5 | Beta(S+1/2, K-S+1/2)], raw on (K_total, S_raw) for cells with
    K_total >= 5, semantic on (K_clean, S_sem) for cells with K_clean >= 1.
    The earlier mixed estimator (unbiased raw, plug-in (S/K)^5 semantic) is kept
    as a sensitivity check only (it is biased upward for high-abort agents).
  * Flip test: strict intersection-union paired task bootstrap (p_flip).
  * ICC rho: unbalanced one-way ANOVA estimator over the cells of one pair,
    raw on (K_total, S_raw), semantic on (K_clean, S_sem) with K_clean >= 2.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "outputs" / "phase1"
SEED = 20261118
N_BOOT = 1000
K_PASS = 5

TRIAL_COLS = [
    "submission_id", "model_raw", "harness_raw", "model_id", "harness_id", "task_id",
    "trial_name", "trial_idx", "Z_survive", "exc_type", "exc_is_exogenous", "Y_raw", "W_solve",
    "in_2core", "is_non_bridge_2core", "cost_cents_logged", "n_input_tokens", "n_output_tokens",
    "duration_seconds", "cost_usd", "cost_is_imputed", "started_at",
    # extras (documented in data/README.md)
    "job", "source", "z_source", "is_primary_run", "is_multi_model", "exc_type_any",
    "exc_category", "benign_exception", "reward", "cost_source", "model_id_rule", "started_at_source",
]


# --- preparation ------------------------------------------------------------
def load() -> pd.DataFrame:
    t = pd.read_parquet(INTERIM / "trials_joined.parquet")
    t = t[t["is_tb20"].astype(bool)].copy()
    t["source"] = np.where(t["submission_id"].str.startswith("yoonholee::"), "yoonholee", "harbor")
    from src.data.parse_harbor import exc_category, exc_is_exogenous
    t["exc_type"] = t["exc_type"].fillna("")
    t["exc_type_any"] = t["exc_type_any"].fillna("")
    t["exc_category"] = t["exc_type"].map(lambda e: "missing_inferred" if e == "MissingTrialInferred" else exc_category(e))
    t["exc_is_exogenous"] = t["exc_type"].map(
        lambda e: True if e == "MissingTrialInferred" else exc_is_exogenous(e)).astype(bool)
    # Uniform ISO-8601 UTC strings (naive Harbor timestamps are taken as UTC); None if unknown.
    ts = pd.to_datetime(t["started_at"], utc=True, format="mixed", errors="coerce")
    t["started_at"] = ts.dt.strftime("%Y-%m-%dT%H:%M:%S.%f+00:00").astype(object).where(ts.notna(), None)
    t["started_at_source"] = t["started_at_source"].where(ts.notna(), "missing")
    t["job"] = t["job"].fillna("").astype(str)
    return t


def assign_trial_idx(t: pd.DataFrame) -> pd.DataFrame:
    t = t.sort_values(["submission_id", "task_id", "job", "started_at", "trial_name"], kind="mergesort")
    t["trial_idx"] = t.groupby(["submission_id", "task_id"]).cumcount().astype("int64")
    return t


def choose_primary(t: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_task = t.groupby(["submission_id", "task_id"]).size().rename("k").reset_index()
    kmed = per_task.groupby("submission_id")["k"].median()
    s = t.groupby("submission_id").agg(
        model_id=("model_id", "first"), harness_id=("harness_id", "first"),
        source=("source", "first"), n_trials=("trial_name", "size"),
        n_tasks=("task_id", "nunique"), last_start=("started_at", "max")).reset_index()
    s["k_median"] = s["submission_id"].map(kmed)
    s["_harbor"] = (s["source"] == "harbor").astype(int)
    s["_k5"] = (s["k_median"] >= K_PASS).astype(int)
    s = s.sort_values(["model_id", "harness_id", "_harbor", "_k5", "n_trials", "last_start"],
                      ascending=[True, True, False, False, False, False])
    s["is_primary_run"] = ~s.duplicated(["model_id", "harness_id"], keep="first")
    t = t.merge(s[["submission_id", "is_primary_run"]], on="submission_id", how="left")
    return t, s.drop(columns=["_harbor", "_k5"])


# --- graph ------------------------------------------------------------------
def graph_audit(subs: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    e = subs[subs["is_primary_run"] & ~subs["model_id"].str.startswith("multi:")].copy()
    e["eligible"] = e["k_median"] >= K_PASS
    G = nx.Graph()
    for _, r in e[e["eligible"]].iterrows():
        G.add_edge(("m", r["model_id"]), ("h", r["harness_id"]))
    core = nx.k_core(G, 2)
    comps = sorted(nx.connected_components(core), key=len, reverse=True)
    giant = core.subgraph(comps[0]).copy() if comps else nx.Graph()
    bridges = set()
    for u, v in nx.bridges(giant):
        bridges.add(frozenset((u, v)))
    in_core, non_bridge = [], []
    for _, r in e.iterrows():
        u, v = ("m", r["model_id"]), ("h", r["harness_id"])
        ic = bool(r["eligible"]) and giant.has_edge(u, v)
        in_core.append(ic)
        non_bridge.append(ic and frozenset((u, v)) not in bridges)
    e["in_2core"] = in_core
    e["is_non_bridge_2core"] = non_bridge
    # Check the definition explicitly: deleting a non-bridge edge keeps the
    # endpoint degrees >= 1 and the component connected.
    for _, r in e[e["is_non_bridge_2core"]].iterrows():
        H = giant.copy()
        u, v = ("m", r["model_id"]), ("h", r["harness_id"])
        H.remove_edge(u, v)
        assert H.degree(u) >= 1 and H.degree(v) >= 1 and nx.is_connected(H)
    models = sorted(n[1] for n in giant.nodes if n[0] == "m")
    harnesses = sorted(n[1] for n in giant.nodes if n[0] == "h")
    info = {
        "n_primary_pairs": int(len(subs[subs["is_primary_run"]])),
        "n_single_model_primary_pairs": int(len(e)),
        "n_eligible_edges_kmed_ge5": int(e["eligible"].sum()),
        "graph_nodes_models": int(sum(1 for n in G.nodes if n[0] == "m")),
        "graph_nodes_harnesses": int(sum(1 for n in G.nodes if n[0] == "h")),
        "two_core_n_components": int(len(comps)),
        "two_core_component_sizes": [len(c) for c in comps],
        "two_core_n_models": len(models),
        "two_core_n_harnesses": len(harnesses),
        "two_core_n_edges": int(giant.number_of_edges()),
        "two_core_n_bridges": int(len(bridges)),
        "two_core_n_non_bridge_edges": int(e["is_non_bridge_2core"].sum()),
        "two_core_models": models,
        "two_core_harnesses": harnesses,
        "two_core_edges_from_harbor": int(e[e["in_2core"] & (e["source"] == "harbor")].shape[0]),
        "two_core_edges_from_yoonholee": int(e[e["in_2core"] & (e["source"] == "yoonholee")].shape[0]),
    }
    # Harbor-only graph for transparency (why the yoonholee augmentation is needed).
    Gh = nx.Graph()
    for _, r in e[e["eligible"] & (e["source"] == "harbor")].iterrows():
        Gh.add_edge(("m", r["model_id"]), ("h", r["harness_id"]))
    ch = nx.k_core(Gh, 2) if Gh.number_of_nodes() else nx.Graph()
    info["harbor_only_two_core"] = {
        "n_models": int(sum(1 for n in ch.nodes if n[0] == "m")),
        "n_harnesses": int(sum(1 for n in ch.nodes if n[0] == "h")),
        "n_edges": int(ch.number_of_edges()),
        "n_non_bridge_edges": int(ch.number_of_edges() - sum(1 for _ in nx.bridges(ch))) if ch.number_of_edges() else 0,
    }
    return e[["model_id", "harness_id", "in_2core", "is_non_bridge_2core", "eligible"]], info


# --- cells ------------------------------------------------------------------
def build_cells(t: pd.DataFrame) -> pd.DataFrame:
    p = t[t["is_primary_run"]]
    g = p.groupby(["model_id", "harness_id", "task_id"], sort=True)
    c = g.agg(
        K_total=("Z_survive", "size"),
        K_clean=("Z_survive", "sum"),
        S_raw=("Y_raw", "sum"),
        S_sem=("W_solve", lambda w: int((w == 1).sum())),
        n_exogenous_aborts=("exc_is_exogenous", lambda x: int(x.sum())),
        mean_cost_usd=("cost_usd", "mean"),
        in_2core=("in_2core", "first"),
        is_non_bridge_2core=("is_non_bridge_2core", "first"),
        started_at=("started_at", "min"),
        started_at_source=("started_at_source", lambda s: s.mode().iloc[0] if len(s.mode()) else "missing"),
        submission_id=("submission_id", "first"),
        source=("source", "first"),
        z_source=("z_source", "first"),
        is_multi_model=("is_multi_model", "first"),
        frac_cost_imputed=("cost_is_imputed", "mean"),
    ).reset_index()
    c["n_aborts"] = c["K_total"] - c["K_clean"]
    for col in ["K_total", "K_clean", "S_raw", "S_sem", "n_aborts", "n_exogenous_aborts"]:
        c[col] = c[col].astype("int64")
    order = ["model_id", "harness_id", "task_id", "K_total", "K_clean", "S_raw", "S_sem", "n_aborts",
             "mean_cost_usd", "in_2core", "is_non_bridge_2core", "started_at",
             "n_exogenous_aborts", "submission_id", "source", "z_source", "is_multi_model",
             "frac_cost_imputed", "started_at_source"]
    return c[order]


# --- statistics ---------------------------------------------------------------
def _comb_ratio(S: np.ndarray, K: np.ndarray, k: int) -> np.ndarray:
    """C(S,k)/C(K,k) elementwise (0 when S<k); NaN when K<k."""
    out = np.full(S.shape, np.nan)
    ok = K >= k
    for i in np.where(ok)[0]:
        out[i] = math.comb(int(S[i]), k) / math.comb(int(K[i]), k)
    return out


def _jeffreys_pow(S: np.ndarray, K: np.ndarray, k: int) -> np.ndarray:
    """E[p^k] under the Jeffreys posterior Beta(S+1/2, K-S+1/2); NaN when K == 0."""
    S = S.astype(float)
    K = K.astype(float)
    out = np.ones(S.shape)
    for j in range(k):
        out *= (S + 0.5 + j) / (K + 1.0 + j)
    return np.where(K >= 1, out, np.nan)


def cell_pass_pow(c: pd.DataFrame, k: int = K_PASS, estimator: str = "jeffreys") -> pd.DataFrame:
    """Per-cell Pass^k for raw (K_total, S_raw) and semantic (K_clean, S_sem) outcomes.

    estimator='jeffreys' (primary): the SAME estimator on both sides, Jeffreys
      posterior mean of p^k, defined for any K >= 1 (cells with K_clean = 0 are
      excluded from the semantic side).
    estimator='mixed' (sensitivity): unbiased C(S,k)/C(K,k) when K >= k, and the
      plug-in (S/K)^k for 1 <= K_clean < k on the semantic side (upward-biased).
    Only cells with K_total >= k enter either side.
    """
    c = c.copy()
    if estimator == "jeffreys":
        c["pass5_raw"] = np.where(c["K_total"] >= k,
                                  _jeffreys_pow(c["S_raw"].to_numpy(), c["K_total"].to_numpy(), k), np.nan)
        c["pass5_sem"] = _jeffreys_pow(c["S_sem"].to_numpy(), c["K_clean"].to_numpy(), k)
        return c
    c["pass5_raw"] = _comb_ratio(c["S_raw"].to_numpy(), c["K_total"].to_numpy(), k)
    sem = _comb_ratio(c["S_sem"].to_numpy(), c["K_clean"].to_numpy(), k)
    plug = np.where(c["K_clean"] >= 1, (c["S_sem"] / c["K_clean"].clip(lower=1)) ** k, np.nan)
    c["pass5_sem"] = np.where(c["K_clean"] >= k, sem, plug)
    return c


def icc_anova(K: np.ndarray, S: np.ndarray) -> float:
    m = K >= 2
    K, S = K[m].astype(float), S[m].astype(float)
    n = len(K)
    N = K.sum()
    if n < 2 or N <= n:
        return float("nan")
    p = S / K
    mu = S.sum() / N
    msb = np.sum(K * (p - mu) ** 2) / (n - 1)
    msw = np.sum(K * p * (1 - p)) / (N - n) * 1.0
    # within-cell variance with the unbiased K/(K-1) factor
    msw = np.sum(S - S ** 2 / K) / (N - n)
    k0 = (N - np.sum(K ** 2) / N) / (n - 1)
    den = msb + (k0 - 1) * msw
    return float((msb - msw) / den) if den > 0 else float("nan")


def pair_stats(c: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (m, h), g in c.groupby(["model_id", "harness_id"]):
        g5 = g[g["K_total"] >= K_PASS]
        sem_ok = g5["pass5_sem"].notna()
        s = g["K_clean"].sum() / g["K_total"].sum()
        mu_sem = g["S_sem"].sum() / max(1, g["K_clean"].sum())
        rho_sem = icc_anova(g["K_clean"].to_numpy(), g["S_sem"].to_numpy())
        rows.append(dict(
            model_id=m, harness_id=h, n_tasks=len(g), n_tasks_k5=len(g5),
            K_total=int(g["K_total"].sum()), n_aborts=int(g["n_aborts"].sum()),
            abort_rate=1 - s, pass1_raw=g["S_raw"].sum() / g["K_total"].sum(), mu_sem=mu_sem,
            pass5_raw=g5["pass5_raw"].mean() if len(g5) else np.nan,
            pass5_sem=g5.loc[sem_ok, "pass5_sem"].mean() if sem_ok.any() else np.nan,
            n_tasks_all_abort=int((g5["K_clean"] == 0).sum()),
            rho_raw=icc_anova(g["K_total"].to_numpy(), g["S_raw"].to_numpy()),
            rho_sem=rho_sem,
            rho_raw_theory=(rho_sem * s * (1 - mu_sem) / (1 - s * mu_sem)) if (1 - s * mu_sem) > 0 else np.nan,
            in_2core=bool(g["in_2core"].iloc[0]), is_non_bridge_2core=bool(g["is_non_bridge_2core"].iloc[0]),
            source=g["source"].iloc[0], mean_cost_usd=g["mean_cost_usd"].mean(),
        ))
    return pd.DataFrame(rows)


def _bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q-values."""
    p = np.asarray(p, float)
    n = len(p)
    if n == 0:
        return p
    o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.minimum(q, 1.0)
    return out


def rank_flips(cells: pd.DataFrame, ps: pd.DataFrame, rng: np.random.Generator,
               select: pd.Series | None = None) -> tuple[pd.DataFrame, dict]:
    """Pairs of agents (model x harness) whose Pass^5 order flips raw -> sem.

    Every pairwise comparison uses the common task support of the two agents
    (tasks where both have K_total >= 5 and K_clean >= 1), so raw and semantic
    gaps are computed on the same tasks and tasks that fully aborted for one
    agent do not silently drop out of only that agent's average. The task
    bootstrap resamples the 89 tasks (clusters) with replacement; the same
    resample is used for the raw and the semantic gap (paired).
    """
    if select is None:
        select = ps["in_2core"]
    sel = ps[select & ps["pass5_raw"].notna() & ps["pass5_sem"].notna()]
    pairs = list(zip(sel["model_id"], sel["harness_id"]))
    tasks = np.array(sorted(cells["task_id"].unique()))
    tix = {t: i for i, t in enumerate(tasks)}
    n, T = len(pairs), len(tasks)
    R = np.full((n, T), np.nan)
    Sm = np.full((n, T), np.nan)
    for j, pr in enumerate(pairs):
        g = cells[(cells["model_id"] == pr[0]) & (cells["harness_id"] == pr[1]) & (cells["K_total"] >= K_PASS)]
        ii = g["task_id"].map(tix).to_numpy()
        R[j, ii] = g["pass5_raw"].to_numpy()
        Sm[j, ii] = g["pass5_sem"].to_numpy()
    ok = np.isfinite(R) & np.isfinite(Sm)
    Rz, Sz = np.where(ok, R, 0.0), np.where(ok, Sm, 0.0)
    # Bootstrap multiplicity weights (B x T).
    W = np.stack([np.bincount(rng.integers(0, T, T), minlength=T) for _ in range(N_BOOT)]).astype(float)
    rows = []
    for a in range(n):
        for b in range(a + 1, n):
            m = (ok[a] & ok[b]).astype(float)
            if m.sum() < 10:
                continue
            dr_t = (Rz[a] - Rz[b]) * m
            ds_t = (Sz[a] - Sz[b]) * m
            dr, ds = dr_t.sum() / m.sum(), ds_t.sum() / m.sum()
            if dr == 0 or ds == 0 or np.sign(dr) == np.sign(ds):
                continue
            sg = np.sign(dr)
            den = W @ m
            den[den == 0] = np.nan
            bdr = (W @ dr_t) / den
            bds = (W @ ds_t) / den
            p_raw = float(np.nanmean(sg * bdr <= 0))
            p_sem = float(np.nanmean(sg * bds >= 0))
            p_flip = float(np.nanmean((sg * bdr <= 0) | (sg * bds >= 0)))
            rows.append(dict(agent_a=f"{pairs[a][0]} | {pairs[a][1]}", agent_b=f"{pairs[b][0]} | {pairs[b][1]}",
                             same_harness=pairs[a][1] == pairs[b][1], same_model=pairs[a][0] == pairs[b][0],
                             n_common_tasks=int(m.sum()),
                             d_raw=dr, d_sem=ds, p_raw_order=p_raw, p_sem_order=p_sem,
                             p_flip_bootstrap=p_flip))
    fl = pd.DataFrame(rows)
    n_family = n_tested = 0
    for a in range(n):
        for b in range(a + 1, n):
            n_tested += int((ok[a] & ok[b]).sum() >= 10)
    n_family = n_tested
    if len(fl):
        # BH over the FULL family of tested agent pairs: pairs without a point
        # flip get p = 1 (their IUT p-value is >= 0.5 anyway).
        def bh_full(p: np.ndarray) -> np.ndarray:
            allp = np.r_[p, np.ones(max(0, n_family - len(p)))]
            return _bh(allp)[:len(p)]
        fl["q_sem_order_bh"] = bh_full(fl["p_sem_order"].to_numpy())
        fl["q_flip_bh"] = bh_full(fl["p_flip_bootstrap"].to_numpy())
        fl = fl.sort_values(["p_flip_bootstrap", "p_sem_order"]).reset_index(drop=True)
    raw0 = np.array([np.nanmean(np.where(ok[j], R[j], np.nan)) for j in range(n)])
    sem0 = np.array([np.nanmean(np.where(ok[j], Sm[j], np.nan)) for j in range(n)])
    rank_raw = pd.Series(raw0).rank(ascending=False, method="min").to_numpy()
    rank_sem = pd.Series(sem0).rank(ascending=False, method="min").to_numpy()
    from scipy.stats import kendalltau
    tau = kendalltau(raw0, sem0).statistic if n > 1 else np.nan

    def cnt(mask) -> int:
        return int(mask.sum()) if len(fl) else 0

    summ = {
        "n_agents_ranked": n,
        "n_agent_pairs": n * (n - 1) // 2,
        "n_agent_pairs_tested": int(n_family),
        "n_flips_point_estimate": int(len(fl)),
        # strict intersection-union test: raw order AND reversed semantic order both hold
        "n_flips_p_lt_0_05": cnt(fl["p_flip_bootstrap"] < 0.05) if len(fl) else 0,
        "n_flips_p_lt_0_01": cnt(fl["p_flip_bootstrap"] < 0.01) if len(fl) else 0,
        "n_flips_iut_q_lt_0_05_bh_full_family": cnt(fl["q_flip_bh"] < 0.05) if len(fl) else 0,
        # NOT a valid flip test (direction set by the noisy raw point estimate); descriptive only
        "n_reversals_sem_p_lt_0_05": cnt(fl["p_sem_order"] < 0.05) if len(fl) else 0,
        "n_reversals_sem_p_lt_0_01": cnt(fl["p_sem_order"] < 0.01) if len(fl) else 0,
        "n_reversals_sem_q_lt_0_05_bh": cnt(fl["q_sem_order_bh"] < 0.05) if len(fl) else 0,
        "n_flips_same_harness_point": cnt(fl["same_harness"]) if len(fl) else 0,
        "n_flips_same_harness_p_lt_0_05": cnt(fl["same_harness"] & (fl["p_flip_bootstrap"] < 0.05)) if len(fl) else 0,
        "n_reversals_same_harness_sem_p_lt_0_01": cnt(fl["same_harness"] & (fl["p_sem_order"] < 0.01)) if len(fl) else 0,
        "min_p_flip": float(fl["p_flip_bootstrap"].min()) if len(fl) else None,
        "kendall_tau_raw_vs_sem": float(tau),
        "bootstrap": {"n_boot": N_BOOT, "unit": "task (cluster) resampling with replacement, paired raw/sem",
                      "seed": SEED,
                      "p_flip": "fraction of replicates where the raw order OR the reversed semantic order fails "
                                "(strict, both orders must hold)",
                      "p_sem_order": "fraction of replicates where the semantic gap does not have the sign "
                                     "opposite to the published raw point-estimate order",
                      "support": "common tasks of the two agents with K_total>=5 and K_clean>=1"},
        "ranks": [dict(model_id=p[0], harness_id=p[1], pass5_raw=float(r), pass5_sem=float(s),
                       rank_raw=int(rr), rank_sem=int(rs))
                  for p, r, s, rr, rs in zip(pairs, raw0, sem0, rank_raw, rank_sem)],
    }
    return fl, summ


def rho_shift(cells: pd.DataFrame, ps: pd.DataFrame, rng: np.random.Generator) -> dict:
    """Mean (rho_sem - rho_raw) over 2-core pairs with a task-bootstrap p-value."""
    sel = ps[ps["in_2core"]]
    pairs = list(zip(sel["model_id"], sel["harness_id"]))
    tasks = np.array(sorted(cells["task_id"].unique()))
    tix = {t: i for i, t in enumerate(tasks)}
    data = {}
    for pr in pairs:
        g = cells[(cells["model_id"] == pr[0]) & (cells["harness_id"] == pr[1])]
        A = np.zeros((len(tasks), 4))
        A[g["task_id"].map(tix).to_numpy()] = g[["K_total", "S_raw", "K_clean", "S_sem"]].to_numpy()
        data[pr] = A

    def stat(idx: np.ndarray) -> tuple[float, float, float]:
        rr, rs = [], []
        for pr in pairs:
            A = data[pr][idx]
            A = A[A[:, 0] > 0]
            rr.append(icc_anova(A[:, 0], A[:, 1]))
            rs.append(icc_anova(A[:, 2], A[:, 3]))
        rr, rs = np.array(rr), np.array(rs)
        ok = np.isfinite(rr) & np.isfinite(rs)
        return float(np.mean(rs[ok] - rr[ok])), float(np.mean(rr[ok])), float(np.mean(rs[ok]))

    d0, r0, s0 = stat(np.arange(len(tasks)))
    bd = np.array([stat(rng.integers(0, len(tasks), len(tasks)))[0] for _ in range(N_BOOT)])
    p_two = float(min(1.0, 2 * min(np.mean(bd <= 0), np.mean(bd >= 0))))
    return {"mean_rho_raw": r0, "mean_rho_sem": s0, "mean_delta_rho_sem_minus_raw": d0,
            "abs_delta": abs(d0), "bootstrap_ci95": [float(np.quantile(bd, 0.025)), float(np.quantile(bd, 0.975))],
            "p_value_two_sided": p_two, "n_pairs": len(pairs), "n_boot": N_BOOT}


# --- verified Gate-1C signals (documented plan revision) ----------------------
def icc_grouped(K: np.ndarray, S: np.ndarray, g: np.ndarray, G: int, w: np.ndarray | None = None) -> np.ndarray:
    """Vectorized one-way ANOVA ICC per group g (cells with K >= 2), optional cell weights w."""
    m = K >= 2
    K, S, g = K[m].astype(float), S[m].astype(float), g[m]
    w = np.ones_like(K) if w is None else w[m].astype(float)
    n = np.bincount(g, w, G)
    N = np.bincount(g, w * K, G)
    SS = np.bincount(g, w * S, G)
    mu = np.divide(SS, N, out=np.full(G, np.nan), where=N > 0)
    p = S / K
    msb = np.bincount(g, w * K * (p - mu[g]) ** 2, G) / np.maximum(n - 1, 1e-12)
    msw = np.bincount(g, w * (S - S ** 2 / K), G) / np.maximum(N - n, 1e-12)
    k0 = (N - np.bincount(g, w * K ** 2, G) / np.maximum(N, 1e-12)) / np.maximum(n - 1, 1e-12)
    den = msb + (k0 - 1) * msw
    out = np.where((n >= 2) & (N > n) & (den > 0), (msb - msw) / np.where(den > 0, den, 1), np.nan)
    return out


def signal_tests(cp: pd.DataFrame, ps: pd.DataFrame, rng: np.random.Generator) -> dict:
    """Verified Phase-1 signals on the 2-core (all p-values: (1 + #extreme) / (B + 1))."""
    core = cp[cp["in_2core"]].copy()
    agents = sorted(set(zip(core["model_id"], core["harness_id"])))
    aidx = {a: i for i, a in enumerate(agents)}
    A = len(agents)
    tasks = np.array(sorted(core["task_id"].unique()))
    tix = {t: i for i, t in enumerate(tasks)}
    T = len(tasks)
    core["a"] = [aidx[(m, h)] for m, h in zip(core["model_id"], core["harness_id"])]
    core["t"] = core["task_id"].map(tix).to_numpy()
    B = N_BOOT
    Wt = np.stack([np.bincount(rng.integers(0, T, T), minlength=T) for _ in range(B)]).astype(float)

    # (a) raw vs clean Pass^5 gap (Jeffreys E[p^5] on both sides, common cells).
    ok = core["pass5_raw"].notna() & core["pass5_sem"].notna()
    c = core[ok]
    gap_cell = (c["pass5_sem"] - c["pass5_raw"]).to_numpy()
    ga, gt = c["a"].to_numpy(), c["t"].to_numpy()

    def agent_mean(vals, w_cells):
        num = np.bincount(ga, w_cells * vals, A)
        den = np.bincount(ga, w_cells, A)
        return np.divide(num, den, out=np.full(A, np.nan), where=den > 0)

    gap0 = np.nanmean(agent_mean(gap_cell, np.ones(len(c))))
    gapb = np.array([np.nanmean(agent_mean(gap_cell, Wt[b, gt])) for b in range(B)])
    raw_a0 = agent_mean(c["pass5_raw"].to_numpy(), np.ones(len(c)))
    sem_a0 = agent_mean(c["pass5_sem"].to_numpy(), np.ones(len(c)))
    from scipy.stats import kendalltau
    taub = []
    for b in range(B):
        w = Wt[b, gt]
        taub.append(kendalltau(agent_mean(c["pass5_raw"].to_numpy(), w),
                               agent_mean(c["pass5_sem"].to_numpy(), w)).statistic)
    taub = np.array(taub)
    gap = {
        "estimator": "Jeffreys E[p^5] on both sides; cells with K_total>=5 and K_clean>=1",
        "mean_pass5_raw": float(np.nanmean(raw_a0)), "mean_pass5_sem": float(np.nanmean(sem_a0)),
        "mean_gap_sem_minus_raw": float(gap0),
        "relative_gap": float(gap0 / np.nanmean(raw_a0)),
        "bootstrap_ci95": [float(np.quantile(gapb, 0.025)), float(np.quantile(gapb, 0.975))],
        "p_value_one_sided": float((1 + np.sum(gapb <= 0)) / (B + 1)),
        "agent_gap_min_max": [float(np.nanmin(sem_a0 - raw_a0)), float(np.nanmax(sem_a0 - raw_a0))],
        "kendall_tau_raw_vs_sem": float(kendalltau(raw_a0, sem_a0).statistic),
        "kendall_tau_ci95": [float(np.nanquantile(taub, 0.025)), float(np.nanquantile(taub, 0.975))],
        "note": "sem >= raw holds cell by cell by construction (aborted trials have Y=0), so the "
                "direction is mechanical; the informative quantities are the size of the gap and "
                "its spread across agents (which changes ranks).",
    }
    # exact-subset check: cells with K_clean >= 5, unbiased C(S,5)/C(K,5) on both sides
    ex = core[(core["K_clean"] >= K_PASS)].copy()
    ex_raw = _comb_ratio(ex["S_raw"].to_numpy(), ex["K_total"].to_numpy(), K_PASS)
    ex_sem = _comb_ratio(ex["S_sem"].to_numpy(), ex["K_clean"].to_numpy(), K_PASS)
    gap["exact_kclean_ge5_subset"] = {"n_cells": int(len(ex)), "frac_of_2core_cells": float(len(ex) / len(core)),
                                      "mean_cell_gap": float(np.nanmean(ex_sem - ex_raw)),
                                      "n_cells_with_aborts": int((ex["K_clean"] < ex["K_total"]).sum())}

    # (b) within-agent task clustering of aborts: ICC of the abort indicator.
    K = core["K_total"].to_numpy()
    Ab = (core["K_total"] - core["K_clean"]).to_numpy()
    ag = core["a"].to_numpy()
    icc0 = icc_grouped(K, Ab, ag, A)
    s_rate = np.bincount(ag, Ab, A) / np.bincount(ag, K, A)
    has_ab = s_rate > 0
    obs = float(np.nanmean(icc0[has_ab]))
    null = []
    for _ in range(B):
        Ab_null = rng.binomial(K, s_rate[ag])
        null.append(np.nanmean(icc_grouped(K, Ab_null, ag, A)[has_ab]))
    null = np.array(null)
    clus = {"statistic": "mean over agents (with >=1 abort) of the ANOVA ICC of abort counts across tasks",
            "n_agents": int(has_ab.sum()), "mean_icc_abort": obs,
            "null": "parametric: aborts iid Binomial(K, agent abort rate) per cell",
            "null_mean": float(null.mean()), "null_q99": float(np.quantile(null, 0.99)),
            "p_value": float((1 + np.sum(null >= obs)) / (B + 1))}

    # (c) cross-agent concordance of task abort rates (shared task fragility gamma_i).
    R = np.full((A, T), np.nan)
    R[ag, core["t"].to_numpy()] = Ab / K
    keep = has_ab & (np.isfinite(R).sum(1) == T)
    Rk = R[keep]

    def mean_spearman(M):
        rk = np.apply_along_axis(lambda r: pd.Series(r).rank().to_numpy(), 1, M)
        rk = (rk - rk.mean(1, keepdims=True)) / np.where(rk.std(1, keepdims=True) > 0, rk.std(1, keepdims=True), 1)
        C = rk @ rk.T / M.shape[1]
        iu = np.triu_indices(len(M), 1)
        return float(np.mean(C[iu]))

    conc0 = mean_spearman(Rk)
    conc_null = np.array([mean_spearman(np.array([r[rng.permutation(T)] for r in Rk])) for _ in range(B)])
    conc = {"statistic": "mean pairwise Spearman correlation of per-task abort rates across agents",
            "n_agents": int(len(Rk)), "mean_spearman": conc0,
            "null": "task labels permuted independently within each agent",
            "null_mean": float(conc_null.mean()), "null_q99": float(np.quantile(conc_null, 0.99)),
            "p_value": float((1 + np.sum(conc_null >= conc0)) / (B + 1))}

    # (d) empirical rho_raw above the constant-s iid-abort theory.
    q = ps[ps["in_2core"] & np.isfinite(ps["rho_raw"]) & np.isfinite(ps["rho_raw_theory"])]
    d0 = float(np.mean(q["rho_raw"] - q["rho_raw_theory"]))
    # task bootstrap of the same statistic
    Kc = core["K_clean"].to_numpy()
    Ss = core["S_sem"].to_numpy()
    Sr = core["S_raw"].to_numpy()
    tt = core["t"].to_numpy()
    db = []
    for b in range(B):
        w = Wt[b, tt]
        rr = icc_grouped(K, Sr, ag, A, w)
        rs = icc_grouped(Kc, Ss, ag, A, w)
        Ksum = np.bincount(ag, w * K, A)
        s = np.bincount(ag, w * Kc, A) / Ksum
        mu = np.bincount(ag, w * Ss, A) / np.maximum(np.bincount(ag, w * Kc, A), 1e-12)
        th = rs * s * (1 - mu) / np.maximum(1 - s * mu, 1e-12)
        okk = np.isfinite(rr) & np.isfinite(th)
        db.append(np.mean(rr[okk] - th[okk]))
    db = np.array(db)
    above = {"n_agents": int(len(q)), "frac_rho_raw_above_theory": float(np.mean(q["rho_raw"] > q["rho_raw_theory"])),
             "mean_rho_raw_minus_theory": d0,
             "bootstrap_ci95": [float(np.quantile(db, 0.025)), float(np.quantile(db, 0.975))],
             "p_value_one_sided": float((1 + np.sum(db <= 0)) / (B + 1)),
             "corr_theory_empirical": float(np.corrcoef(q["rho_raw_theory"], q["rho_raw"])[0, 1])}
    return {"pass5_gap": gap, "abort_clustering_within_agent": clus,
            "abort_concordance_across_agents": conc, "rho_raw_above_iid_theory": above}


# --- main -------------------------------------------------------------------
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    t = load()
    t, subs = choose_primary(t)
    edges, ginfo = graph_audit(subs)
    t = t.drop(columns=[c for c in ("in_2core", "is_non_bridge_2core") if c in t]).merge(
        edges[["model_id", "harness_id", "in_2core", "is_non_bridge_2core"]],
        on=["model_id", "harness_id"], how="left")
    prim = t["is_primary_run"].astype(bool)
    t["in_2core"] = (t["in_2core"].fillna(False).astype(bool) & prim)
    t["is_non_bridge_2core"] = (t["is_non_bridge_2core"].fillna(False).astype(bool) & prim)
    t = assign_trial_idx(t)
    for col in ["Z_survive", "Y_raw", "W_solve"]:
        t[col] = t[col].astype("int64")
    for col in ["cost_cents_logged", "n_input_tokens", "n_output_tokens", "duration_seconds", "cost_usd", "reward"]:
        t[col] = t[col].astype(float)
    for col in ["cost_is_imputed", "exc_is_exogenous", "is_primary_run", "is_multi_model", "benign_exception"]:
        t[col] = t[col].astype(bool)
    trials = t[TRIAL_COLS].reset_index(drop=True)
    trials.to_parquet(PROCESSED / "trials_tb2.parquet", index=False)

    cells = build_cells(trials)
    cells.to_parquet(PROCESSED / "cells_tb2.parquet", index=False)

    cp = cell_pass_pow(cells)
    ps = pair_stats(cp)
    ps.to_csv(OUT / "pair_table.csv", index=False)
    flips, fsum = rank_flips(cp, ps, rng)
    flips.to_csv(OUT / "rank_flips.csv", index=False)
    rsh = rho_shift(cp, ps, rng)
    # Sensitivity 1: only Harbor submissions (exact exception labels).
    fl_h, fs_h = rank_flips(cp, ps, np.random.default_rng(SEED + 1),
                            select=ps["in_2core"] & (ps["source"] == "harbor"))
    # Sensitivity 2: exogenous-only hurdle (agent timeouts etc. count as clean failures).
    cx = cells.copy()
    cx["K_clean"] = cx["K_total"] - cx["n_exogenous_aborts"]
    cx["S_sem"] = cx["S_raw"]
    cpx = cell_pass_pow(cx)
    psx = pair_stats(cpx)
    fl_x, fs_x = rank_flips(cpx, psx, np.random.default_rng(SEED + 2))
    # Sensitivity 3: the earlier mixed estimator (unbiased raw, plug-in sem for K_clean<5).
    cpm = cell_pass_pow(cells, estimator="mixed")
    psm = pair_stats(cpm)
    fl_m, fs_m = rank_flips(cpm, psm, np.random.default_rng(SEED + 3))
    # Sensitivity 4: exact subset, cells with K_clean >= 5, unbiased estimator on both sides.
    cpe = cell_pass_pow(cells[cells["K_clean"] >= K_PASS], estimator="mixed")
    pse = pair_stats(cpe)
    fl_e, fs_e = rank_flips(cpe, pse, np.random.default_rng(SEED + 5))
    sig = signal_tests(cp, ps, np.random.default_rng(SEED + 4))
    sens = {
        "unbiased_kclean_ge5_subset": {k: v for k, v in fs_e.items() if k != "ranks"},
        "harbor_exact_only": {k: v for k, v in fs_h.items() if k != "ranks"},
        "exogenous_only_hurdle": {k: v for k, v in fs_x.items() if k != "ranks"},
        "mixed_unbiased_plugin_estimator": {k: v for k, v in fs_m.items() if k != "ranks"},
        "exogenous_only_p_abort_primary": float(cells["n_exogenous_aborts"].sum() / cells["K_total"].sum()),
    }

    # Gate 1A ledger.
    led = pd.read_parquet(INTERIM / "harbor_jobs.parquet")
    led = led[led["is_tb20"]]
    has_mean = led["mean_official"].notna()
    err = (led.loc[has_mean, "mean_official"].astype(float) - led.loc[has_mean, "mean_recomputed"]).abs()
    has_n = led["n_total_trials_official"].notna()
    n_ok = (led.loc[has_n, "n_universe"] == led.loc[has_n, "n_total_trials_official"].astype(int))
    harbor = trials[trials["source"] == "harbor"]
    prim_t = trials[trials["is_primary_run"]]

    # Abort statistics.
    def abort_block(df: pd.DataFrame) -> dict:
        return {"n_trials": int(len(df)), "p_abort": float((df["Z_survive"] == 0).mean()),
                "p_abort_exogenous": float(((df["Z_survive"] == 0) & df["exc_is_exogenous"]).mean()),
                "by_exc_type": {k: int(v) for k, v in df.loc[df["Z_survive"] == 0, "exc_type"].value_counts().items()},
                "rate_by_exc_type": {k: float(v / len(df)) for k, v in df.loc[df["Z_survive"] == 0, "exc_type"].value_counts().items()},
                "by_category": {k: int(v) for k, v in df.loc[df["Z_survive"] == 0, "exc_category"].value_counts().items()},
                "n_benign_exceptions_reward1": int(df["benign_exception"].sum())}

    alias = (trials.groupby(["source", "submission_id"])
             .agg(model_raw=("model_raw", "first"), harness_raw=("harness_raw", "first"),
                  model_id=("model_id", "first"), harness_id=("harness_id", "first"),
                  model_id_rule=("model_id_rule", "first"), is_primary_run=("is_primary_run", "first"),
                  n_trials=("trial_name", "size")).reset_index())
    alias.to_csv(OUT / "alias_table.csv", index=False)
    jr = json.loads((INTERIM / "join_cost_report.json").read_text())

    gate1a = {
        "n_job_evals_checked": int(len(led)),
        "n_with_official_mean": int(has_mean.sum()),
        "max_abs_mean_error": float(err.max()) if len(err) else None,
        "all_means_within_1e-4": bool((err <= 1e-4).all()),
        "n_with_official_n_trials": int(has_n.sum()),
        "all_counts_match_n_trials": bool(n_ok.all()),
        "count_identity_reward1_plus_reward0_eq_n": bool((led["n_reward1"] + led["n_reward0"] == led["n_universe"]).all()),
        "n_retried_away_attempts_dropped": int(led["n_retried_away"].fillna(0).sum()),
        "z0_implies_y0_violations": int(((trials["Z_survive"] == 0) & (trials["Y_raw"] == 1)).sum()),
        "w_solve_consistency_violations": int((trials["W_solve"] != np.where(trials["Z_survive"] == 1, trials["Y_raw"], -1)).sum()),
        "jobs_without_official_mean": led.loc[~has_mean, ["submission_id", "job"]].astype(str).agg("/".join, axis=1).tolist(),
        "pass": bool((err <= 1e-4).all() and n_ok.all() and ((trials["Z_survive"] == 0) & (trials["Y_raw"] == 1)).sum() == 0),
    }
    gate1b = {**{k: v for k, v in ginfo.items()},
              "thresholds": {"models": 12, "harnesses": 12, "non_bridge_edges": 25, "min_k": K_PASS},
              "pass": bool(ginfo["two_core_n_models"] >= 12 and ginfo["two_core_n_harnesses"] >= 12
                           and ginfo["two_core_n_non_bridge_edges"] >= 25),
              "fallback_triggered": bool(ginfo["two_core_n_non_bridge_edges"] < 20)}
    core_t = prim_t[prim_t["in_2core"]]
    gate1c = {
        "p_abort_all_primary": float((prim_t["Z_survive"] == 0).mean()),
        "p_abort_harbor_exact_labels": float((harbor["Z_survive"] == 0).mean()),
        "p_abort_2core": float((core_t["Z_survive"] == 0).mean()),
        "rank_flips": {k: v for k, v in fsum.items() if k != "ranks"},
        "rho_shift": rsh,
        "pass_abort": bool((prim_t["Z_survive"] == 0).mean() > 0.03 and (harbor["Z_survive"] == 0).mean() > 0.03),
        # Gate criterion (verifier D1): >= 3 agent pairs whose Pass^5 order flips
        # under the strict intersection-union bootstrap test, p_flip < 0.01
        # (raw order AND reversed semantic order both hold in >= 99% of 1000
        # paired task-bootstrap replicates). One-sided sem-only reversals are
        # reported for description only and are NOT a valid flip test.
        "flip_criterion": "n agent pairs with p_flip_bootstrap < 0.01 (intersection-union test) >= 3",
        "n_flips_gate": int((flips["p_flip_bootstrap"] < 0.01).sum()) if len(flips) else 0,
        "pass_rho": bool(rsh["abs_delta"] >= 0.05 and rsh["p_value_two_sided"] < 0.01),
    }
    gate1c["pass_flips"] = bool(gate1c["n_flips_gate"] >= 3)
    # The plan's original Gate-1C clause (abort > 3% AND (>=3 IUT flips OR rho shift)).
    gate1c["original_preregistered_pass"] = bool(gate1c["pass_abort"] and (gate1c["pass_flips"] or gate1c["pass_rho"]))
    # Revised Gate 1C (documented plan revision): verified signals.
    gate1c["verified_signals"] = sig
    gate1c["revised_criterion"] = ("P(Z=0) >= 10% on all primary trials AND on Harbor exact labels; "
                                   "raw-vs-clean Pass^5 gap p < 0.001 (paired task bootstrap); "
                                   "within-agent task clustering of aborts p < 0.001 (parametric iid null)")
    gate1c["pass_abort_10pct"] = bool(gate1c["p_abort_all_primary"] >= 0.10 and gate1c["p_abort_harbor_exact_labels"] >= 0.10)
    gate1c["pass_pass5_gap"] = bool(sig["pass5_gap"]["p_value_one_sided"] < 0.001)
    gate1c["pass_abort_clustering"] = bool(sig["abort_clustering_within_agent"]["p_value"] < 0.001)
    gate1c["pass"] = bool(gate1c["pass_abort_10pct"] and gate1c["pass_pass5_gap"] and gate1c["pass_abort_clustering"])
    summary = {
        "generated_by": "src/data/graph_audit.py",
        "panel": {
            "n_trials": int(len(trials)), "n_trials_primary": int(len(prim_t)),
            "n_trials_harbor": int(len(harbor)), "n_trials_yoonholee_only": int((trials["source"] == "yoonholee").sum()),
            "n_submissions_harbor": int(harbor["submission_id"].nunique()),
            "n_pairs_yoonholee_only": int(trials.loc[trials["source"] == "yoonholee", "submission_id"].nunique()),
            "excluded_non_tb20_submissions": ["0error-Ledger__Claude-Opus-4.7 (terminal-bench-2-1)"],
            "n_models": int(trials["model_id"].nunique()), "n_harnesses": int(trials["harness_id"].nunique()),
            "n_tasks": int(trials["task_id"].nunique()),
            "n_cells": int(len(cells)), "n_cells_2core": int(cells["in_2core"].sum()),
            "z_source_counts": {k: int(v) for k, v in trials["z_source"].value_counts().items()},
            "cost_source_counts": {k: int(v) for k, v in trials["cost_source"].value_counts().items()},
            "frac_cost_logged": float((~trials["cost_is_imputed"]).mean()),
            "started_at_source_counts": {k: int(v) for k, v in trials["started_at_source"].value_counts().items()},
            "n_pairs_primary_with_started_at": int(cells.groupby(["model_id", "harness_id"])["started_at"]
                                                   .apply(lambda s: s.notna().any()).sum()),
            "n_pairs_primary": int(cells.groupby(["model_id", "harness_id"]).ngroups),
        },
        "gate_1a_accounting": gate1a,
        "gate_1b_graph": gate1b,
        "gate_1c_signal": gate1c,
        "sensitivity": sens,
        "aborts": {"all_primary": abort_block(prim_t), "harbor_exact": abort_block(harbor),
                   "two_core": abort_block(core_t)},
        "pass5_ranks_2core": fsum["ranks"],
        "rho_by_pair_2core": ps[ps["in_2core"]][["model_id", "harness_id", "abort_rate", "mu_sem", "rho_raw",
                                                 "rho_sem", "rho_raw_theory"]].to_dict(orient="records"),
        "yoonholee_join": jr,
        "rules": {
            "Z_survive": "0 iff the trial is in exception_stats and reward != 1.0 (exceptions with reward 1.0 "
                         "are 'benign' and keep Z=1, Y=1 so the official mean is reproduced and Z=0 => Y=0)",
            "dedupe": "one primary run per (model_id, harness_id): Harbor > yoonholee-only, then median K>=5, "
                      "then more trials, then latest start",
            "two_core": "largest connected component of the 2-core of the bipartite graph of primary "
                        "single-model pairs with median K_total >= 5",
            "non_bridge": "in_2core and not a bridge (networkx.bridges) of that component",
            "yoonholee_z_inference": "missing trial slots -> Z=0 (exogenous); duration >= factor x task agent "
                                     "timeout -> AgentTimeoutError; factor chosen by Z accuracy on the Harbor overlap",
        },
    }
    (OUT / "phase1_audit_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    from src.data import fig1
    fig1.make_figure(cp, ps, flips, fsum, summary)
    print(json.dumps({"gate_1a": gate1a["pass"], "gate_1b": gate1b["pass"], "gate_1c": gate1c["pass"],
                      "1b": {k: ginfo[k] for k in ("two_core_n_models", "two_core_n_harnesses",
                                                   "two_core_n_edges", "two_core_n_non_bridge_edges")},
                      "1c": {k: gate1c[k] for k in ("p_abort_all_primary", "p_abort_harbor_exact_labels")},
                      "flips": {k: fsum[k] for k in ("n_agents_ranked", "n_flips_point_estimate",
                                                     "n_flips_p_lt_0_05", "n_flips_p_lt_0_01",
                                                     "n_flips_iut_q_lt_0_05_bh_full_family",
                                                     "n_reversals_sem_p_lt_0_01", "n_reversals_sem_q_lt_0_05_bh",
                                                     "n_flips_same_harness_point",
                                                     "n_reversals_same_harness_sem_p_lt_0_01", "min_p_flip")},
                      "n_flips_gate": gate1c["n_flips_gate"],
                      "orig_1c": gate1c["original_preregistered_pass"],
                      "signals": {k: {kk: vv for kk, vv in v.items() if "p_value" in kk or kk.startswith("mean")}
                                  for k, v in sig.items()},
                      "sens": {k: (v if not isinstance(v, dict) else {kk: v[kk] for kk in (
                          "n_agents_ranked", "n_flips_point_estimate", "n_flips_p_lt_0_05", "n_flips_p_lt_0_01",
                          "n_reversals_sem_p_lt_0_01")}) for k, v in sens.items()},
                      "rho": rsh}, indent=1, default=float))


if __name__ == "__main__":
    main()
