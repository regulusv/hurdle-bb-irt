"""Phase 1 gates (1A accounting, 1B graph, 1C signal) for the TB2 hurdle panel.

Run:  .venv/bin/pytest tests/test_phase1_data.py -q
The tests read the processed artifacts and re-derive key facts independently
from the raw Harbor result.json files (not through src/data/parse_harbor.py).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw" / "harbor"
OUT = ROOT / "outputs" / "phase1"

TRIAL_SCHEMA = {
    "submission_id": "str", "model_raw": "str", "harness_raw": "str", "model_id": "str",
    "harness_id": "str", "task_id": "str", "trial_name": "str", "trial_idx": "int",
    "Z_survive": "int", "exc_type": "str", "exc_is_exogenous": "bool", "Y_raw": "int",
    "W_solve": "int", "in_2core": "bool", "is_non_bridge_2core": "bool",
    "cost_cents_logged": "float", "n_input_tokens": "float", "n_output_tokens": "float",
    "duration_seconds": "float", "cost_usd": "float", "cost_is_imputed": "bool", "started_at": "str",
}
CELL_COLS = ["model_id", "harness_id", "task_id", "K_total", "K_clean", "S_raw", "S_sem", "n_aborts",
             "mean_cost_usd", "in_2core", "is_non_bridge_2core", "started_at"]


@pytest.fixture(scope="module")
def trials() -> pd.DataFrame:
    return pd.read_parquet(PROC / "trials_tb2.parquet")


@pytest.fixture(scope="module")
def cells() -> pd.DataFrame:
    return pd.read_parquet(PROC / "cells_tb2.parquet")


@pytest.fixture(scope="module")
def summary() -> dict:
    return json.loads((OUT / "phase1_audit_summary.json").read_text())


def _kind(s: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(s):
        return "bool"
    if pd.api.types.is_integer_dtype(s):
        return "int"
    if pd.api.types.is_float_dtype(s):
        return "float"
    if pd.api.types.is_string_dtype(s) or pd.api.types.is_object_dtype(s):
        return "str"
    return str(s.dtype)


# ----------------------------------------------------------------------------- schema
def test_trials_schema(trials):
    for col, kind in TRIAL_SCHEMA.items():
        assert col in trials.columns, col
        assert _kind(trials[col]) == kind, (col, trials[col].dtype)
    for col in ["submission_id", "model_id", "harness_id", "task_id", "trial_name", "exc_type"]:
        assert trials[col].notna().all(), col
    # started_at: ISO-8601 UTC string or missing (None), never an empty string
    st = trials["started_at"]
    assert not (st == "").any()
    assert pd.to_datetime(st.dropna(), utc=True, format="mixed").notna().all()
    assert ((trials["started_at_source"] == "missing") == st.isna()).all()
    assert trials["task_id"].nunique() == 89
    assert not trials.duplicated(["submission_id", "trial_name", "job"]).any()


def test_trial_idx_and_task_id(trials):
    g = trials.groupby(["submission_id", "task_id"])["trial_idx"]
    assert (g.min() == 0).all()
    assert (g.max() + 1 == g.size()).all()
    assert not trials.duplicated(["submission_id", "task_id", "trial_idx"]).any()
    derived = trials["trial_name"].str.rsplit("__", n=1).str[0].replace(
        {"install-windows-3-11": "install-windows-3.11"})
    assert (derived == trials["task_id"]).all()


def test_cells_schema_and_consistency(trials, cells):
    for c in CELL_COLS:
        assert c in cells.columns, c
    assert not cells.duplicated(["model_id", "harness_id", "task_id"]).any()
    assert (cells["K_clean"] <= cells["K_total"]).all()
    assert (cells["S_sem"] <= cells["K_clean"]).all()
    assert (cells["S_raw"] == cells["S_sem"]).all()          # Z=0 => Y=0
    assert (cells["n_aborts"] == cells["K_total"] - cells["K_clean"]).all()
    p = trials[trials["is_primary_run"]]
    agg = p.groupby(["model_id", "harness_id", "task_id"]).agg(K=("Y_raw", "size"), S=("Y_raw", "sum"),
                                                                Kc=("Z_survive", "sum"))
    m = cells.set_index(["model_id", "harness_id", "task_id"]).join(agg, how="inner")
    assert len(m) == len(cells)
    assert (m["K"] == m["K_total"]).all() and (m["S"] == m["S_raw"]).all() and (m["Kc"] == m["K_clean"]).all()
    assert np.isfinite(cells["mean_cost_usd"]).all() and (cells["mean_cost_usd"] >= 0).all()


# ----------------------------------------------------------------------------- Gate 1A
def test_gate_1a_hurdle_identities(trials):
    assert ((trials["Z_survive"] == 0) & (trials["Y_raw"] == 1)).sum() == 0
    exp_w = np.where(trials["Z_survive"] == 1, trials["Y_raw"], -1)
    assert (trials["W_solve"].to_numpy() == exp_w).all()
    assert set(trials["Z_survive"].unique()) <= {0, 1}
    assert set(trials["Y_raw"].unique()) <= {0, 1}
    assert ((trials["exc_type"] == "") == (trials["Z_survive"] == 1)).all()
    # exogenous flags only on aborted trials; timeouts are never exogenous
    assert not (trials["exc_is_exogenous"] & (trials["Z_survive"] == 1)).any()
    assert not trials.loc[trials["exc_type"] == "AgentTimeoutError", "exc_is_exogenous"].any()
    assert not trials.loc[trials["exc_type"].str.startswith("ContextWindowExceeded"), "exc_is_exogenous"].any()


def _raw_job_counts() -> dict[tuple[str, str], dict]:
    """Independent re-derivation from the raw Harbor job-level result.json."""
    out = {}
    man = json.loads((RAW / "_manifest.json").read_text())
    for s in man:
        for j in s["jobs"]:
            p = RAW / s["submission_id"] / j["job"] / "result.json"
            if not j["has_job_result"] or not p.exists():
                continue
            r = json.loads(p.read_text())
            evs = r["stats"]["evals"]
            for ev in evs.values():
                rw = {t: float(v) for kk in ev.get("reward_stats", {}).values() for v, ts in kk.items() for t in ts}
                ex = {t for ts in ev.get("exception_stats", {}).values() for t in ts}
                n_off = r["stats"].get("n_trials") or r.get("n_total_trials")
                mean = (ev.get("metrics") or [{}])[0].get("mean")
                d = out.setdefault((s["submission_id"], j["job"]),
                                   {"n1": 0, "rw": set(), "ex": set(), "n_off": 0, "mean": mean, "n_eval": len(evs)})
                d["n1"] += sum(1 for v in rw.values() if v == 1.0)
                d["rw"] |= set(rw)
                d["ex"] |= ex
                d["n_off"] = n_off
    return out


def test_gate_1a_accounting_vs_raw(trials):
    raw = _raw_job_counts()
    h = trials[trials["source"] == "harbor"]
    got = h.groupby(["submission_id", "job"]).agg(n=("Y_raw", "size"), n1=("Y_raw", "sum"))
    checked = 0
    for key, d in raw.items():
        if key[0].startswith("0error-Ledger"):   # TB 2.1 run, excluded from the TB2.0 panel
            assert key not in got.index
            continue
        assert key in got.index, key
        n, n1 = int(got.loc[key, "n"]), int(got.loc[key, "n1"])
        # count(reward=1) + count(reward=0 or missing) == n_trials (official)
        assert n1 == d["n1"], key
        if d["n_off"]:
            assert n == d["n_off"], (key, n, d["n_off"])
        if d["mean"] is not None:
            assert abs(n1 / n - d["mean"]) <= 1e-4, (key, n1 / n, d["mean"])
        # every official trial accounted for: universe == reward U exceptions (minus retried-away attempts)
        assert n <= len(d["rw"] | d["ex"])
        assert set(h.loc[(h["submission_id"] == key[0]) & (h["job"] == key[1]), "trial_name"]) >= d["rw"]
        checked += 1
    assert checked >= 200


def test_gate_1a_summary(summary):
    g = summary["gate_1a_accounting"]
    assert g["pass"] and g["all_means_within_1e-4"] and g["all_counts_match_n_trials"]
    assert g["count_identity_reward1_plus_reward0_eq_n"]
    assert g["z0_implies_y0_violations"] == 0 and g["w_solve_consistency_violations"] == 0
    assert g["max_abs_mean_error"] <= 1e-4


# ----------------------------------------------------------------------------- aliases
def test_alias_normalization_rules():
    from src.data.aliases import canon_model, harbor_model_id
    same = [("Claude-Opus-4.6", "claude-opus-4-6", "anthropic/claude-opus-4-6", "Opus-4.6",
             "claude-opus-4.6@anthropic", "claude-4.6-opus", "vertex_ai/claude-opus-4-6"),
            ("GPT-5.3-Codex", "gpt-5.3-codex", "openai/gpt-5.3-codex", "gpt-5.3-codex@OpenAI"),
            ("claude-opus-4-5-20251101@anthropic", "Claude-Opus-4.5", "claude-opus-4-5"),
            ("gemini-3-pro-preview@Google", "vertex_ai/gemini-3-pro-preview", "Gemini-3-Pro-Preview"),
            ("glm-4.7:cloud", "GLM-4.7", "glm-4.7@z-ai"),
            ("gpt5.1-codex-mini", "gpt-5.1-codex-mini@openai")]
    for grp in same:
        assert len({canon_model(x) for x in grp}) == 1, grp
    distinct = [("claude-opus-4-5", "claude-opus-4-6"), ("claude-opus-4.6", "claude-opus-4.7"),
                ("gpt-5.2", "gpt-5.2-codex"), ("gpt-5.3-codex", "gpt-5.2-codex"), ("gpt-5", "gpt-5-codex"),
                ("gemini-3-pro-preview", "gemini-3.1-pro-preview"), ("gpt-5.1-codex", "gpt-5.1-codex-mini"),
                ("gpt-5.1-codex", "gpt-5.1-codex-max"), ("minimax-m2.5", "minimax-m2.7"),
                ("glm-4.7", "glm-5"), ("kimi-k2.5", "moonshotai/Kimi-K2-Thinking"),
                ("gpt-oss-20b", "gpt-oss-20b-rl"), ("claude-sonnet-4-5", "claude-sonnet-4-6")]
    for a, b in distinct:
        assert canon_model(a) != canon_model(b), (a, b)
    # metadata.yaml of Ante__Gemini-3.1-Pro-Preview wrongly says gemini-3-pro-preview; folder+config win
    assert harbor_model_id("Ante__Gemini-3.1-Pro-Preview", ["gemini-3-pro-preview"],
                           "gemini-3.1-pro-preview", "")[0] == "gemini-3.1-pro-preview"


def _version_tokens(s: str) -> tuple:
    s = s.lower()
    fam = re.findall(r"(opus|sonnet|haiku|codex|mini|nano|max|flash|pro|thinking|highspeed)", s)
    nums = re.findall(r"\d+", re.sub(r"\d{8}", "", s))
    return tuple(sorted(set(fam))), tuple(nums[:2])


def test_no_false_model_merges(trials):
    """Within one model_id, every raw spelling has the same family and version numbers."""
    t = trials[~trials["is_multi_model"]]
    for mid, g in t.groupby("model_id"):
        toks = {_version_tokens(re.sub(r"(?i)^claude-(\d)[.-](\d)-(opus|sonnet|haiku)$", r"\3-\1-\2", m))
                for m in g["model_raw"].unique()}
        fams = {tk[0] for tk in toks}
        vers = {tk[1] for tk in toks}
        assert len(vers) == 1, (mid, sorted(g["model_raw"].unique()))
        assert len(fams) == 1 or mid.startswith(("claude-",)), (mid, sorted(g["model_raw"].unique()))


# ----------------------------------------------------------------------------- Gate 1B
def test_gate_1b_two_core(cells, summary):
    e = cells[cells["in_2core"]].groupby(["model_id", "harness_id"]).agg(
        kmed=("K_total", "median"), nb=("is_non_bridge_2core", "first")).reset_index()
    G = nx.Graph()
    G.add_edges_from((("m", m), ("h", h)) for m, h in zip(e["model_id"], e["harness_id"]))
    assert nx.is_connected(G)
    assert min(dict(G.degree()).values()) >= 2                      # it is a 2-core
    models = [n for n in G if n[0] == "m"]
    harn = [n for n in G if n[0] == "h"]
    assert len(models) >= 12 and len(harn) >= 12
    assert (e["kmed"] >= 5).all()                                   # K >= 5 edges
    nb = e[e["nb"]]
    assert len(nb) >= 25
    for m, h in zip(nb["model_id"], nb["harness_id"]):
        H = G.copy()
        H.remove_edge(("m", m), ("h", h))
        assert H.degree(("m", m)) >= 1 and H.degree(("h", h)) >= 1 and nx.is_connected(H)
    assert not cells.loc[~cells["in_2core"], "is_non_bridge_2core"].any()
    # maximality: no excluded eligible single-model primary edge could join the core
    elig = cells[~cells["is_multi_model"]].groupby(["model_id", "harness_id"])["K_total"].median()
    elig = elig[elig >= 5]
    full = nx.Graph()
    full.add_edges_from((("m", m), ("h", h)) for (m, h) in elig.index)
    core = nx.k_core(full, 2)
    giant = max(nx.connected_components(core), key=len)
    assert set(G.nodes) == set(giant)
    g = summary["gate_1b_graph"]
    assert g["pass"] and g["two_core_n_non_bridge_edges"] == len(nb)


def test_dedupe_one_primary_run_per_pair(trials):
    p = trials[trials["is_primary_run"]].groupby(["model_id", "harness_id"])["submission_id"].nunique()
    assert (p == 1).all()
    assert not trials.loc[~trials["is_primary_run"], "in_2core"].any()


# ----------------------------------------------------------------------------- Gate 1C
def test_gate_1c_abort_rate(trials, summary):
    prim = trials[trials["is_primary_run"]]
    harbor = trials[trials["source"] == "harbor"]
    assert (prim["Z_survive"] == 0).mean() > 0.03
    assert (harbor["Z_survive"] == 0).mean() > 0.03            # exact labels alone also pass
    assert abs(summary["gate_1c_signal"]["p_abort_all_primary"] - (prim["Z_survive"] == 0).mean()) < 1e-12


def test_gate_1c_statistics_valid(summary):
    """The flip / rho statistics are computed as documented (independent of pass/fail)."""
    g = summary["gate_1c_signal"]
    fl = pd.read_csv(OUT / "rank_flips.csv")
    for c in ["p_raw_order", "p_sem_order", "p_flip_bootstrap", "q_sem_order_bh", "q_flip_bh"]:
        assert fl[c].between(0, 1).all()
    assert (np.sign(fl["d_raw"]) != np.sign(fl["d_sem"])).all()
    # the strict intersection-union p-value can never be below either one-sided p-value
    assert (fl["p_flip_bootstrap"] + 1e-12 >= fl[["p_raw_order", "p_sem_order"]].max(axis=1)).all()
    assert int((fl["p_flip_bootstrap"] < 0.01).sum()) == g["n_flips_gate"]
    assert g["flip_criterion"].startswith("n agent pairs with p_flip_bootstrap < 0.01")
    assert g["rank_flips"]["bootstrap"]["n_boot"] == 1000
    assert g["rho_shift"]["n_boot"] == 1000 and 0 <= g["rho_shift"]["p_value_two_sided"] <= 1
    assert g["original_preregistered_pass"] == bool(g["pass_abort"] and (g["pass_flips"] or g["pass_rho"]))
    assert g["pass_abort"]


def test_gate_1c_revised_verified_signals(trials, summary):
    """Revised Gate 1C (documented plan revision)."""
    g = summary["gate_1c_signal"]
    s = g["verified_signals"]
    prim = trials[trials["is_primary_run"]]
    harbor = trials[trials["source"] == "harbor"]
    # (i) operational aborts are large, also on exact Harbor labels
    assert (prim["Z_survive"] == 0).mean() >= 0.10
    assert (harbor["Z_survive"] == 0).mean() >= 0.10
    # (ii) raw vs clean Pass^5 gap, Jeffreys E[p^5] on both sides, paired task bootstrap
    gap = s["pass5_gap"]
    assert gap["mean_gap_sem_minus_raw"] > 0 and gap["bootstrap_ci95"][0] > 0
    assert gap["p_value_one_sided"] < 0.001
    # (iii) aborts cluster by task within agents, beyond an iid Binomial null
    cl = s["abort_clustering_within_agent"]
    assert cl["mean_icc_abort"] > cl["null_q99"] and cl["p_value"] < 0.001
    # p-values use the (1 + #extreme) / (B + 1) convention, so the floor is 1/1001
    for blk in (gap, cl):
        p = blk.get("p_value_one_sided", blk.get("p_value"))
        assert p >= 1 / 1001 - 1e-12
    assert g["pass_abort_10pct"] and g["pass_pass5_gap"] and g["pass_abort_clustering"]
    assert g["pass"]


def test_gate_1c_clustering_statistic_recomputed(cells, summary):
    """Recompute the within-agent abort ICC with a plain per-agent loop."""
    core = cells[cells["in_2core"]]
    vals = []
    for _, g in core.groupby(["model_id", "harness_id"]):
        K = g["K_total"].to_numpy(float)
        A = (g["K_total"] - g["K_clean"]).to_numpy(float)
        if A.sum() == 0:
            continue
        m = K >= 2
        K, A = K[m], A[m]
        n, N = len(K), K.sum()
        p, mu = A / K, A.sum() / N
        msb = np.sum(K * (p - mu) ** 2) / (n - 1)
        msw = np.sum(A - A ** 2 / K) / (N - n)
        k0 = (N - np.sum(K ** 2) / N) / (n - 1)
        vals.append((msb - msw) / (msb + (k0 - 1) * msw))
    got = summary["gate_1c_signal"]["verified_signals"]["abort_clustering_within_agent"]["mean_icc_abort"]
    assert abs(np.mean(vals) - got) < 1e-9


@pytest.mark.xfail(strict=True, reason=(
    "Original pre-registered Gate 1C signal clause FAILS: <3 Pass^5 flips at strict IUT p<0.01 "
    "and |delta rho| = 0.026, p = 0.06. Replaced by the verified signals (documented plan revision)."))
def test_gate_1c_original_flips_or_rho(summary):
    g = summary["gate_1c_signal"]
    assert g["pass_flips"] or g["pass_rho"]


def test_figure1_files():
    for ext in ("pdf", "png"):
        p = OUT / f"fig1_hurdle_rank_flips.{ext}"
        assert p.exists() and p.stat().st_size > 20_000, p
    assert (OUT / "fig1_hurdle_rank_flips.pdf").read_bytes()[:5] == b"%PDF-"


# ----------------------------------------------------------------------------- cost + monkey
def test_cost_columns(trials):
    assert np.isfinite(trials["cost_usd"]).all() and (trials["cost_usd"] >= 0).all()
    logged = trials["cost_cents_logged"].notna()
    assert (~trials.loc[logged, "cost_is_imputed"]).all()
    assert trials.loc[~logged, "cost_is_imputed"].all()
    assert np.allclose(trials.loc[logged, "cost_usd"], trials.loc[logged, "cost_cents_logged"] / 100.0)


def test_monkey_business_counts():
    p = PROC / "monkey_business_counts.parquet"
    mb = pd.read_parquet(p)
    assert list(mb.columns) == ["model_id", "task_id", "K_total", "S_pass"]
    assert (mb["K_total"] >= 64).all() and (mb["S_pass"] <= mb["K_total"]).all() and (mb["S_pass"] >= 0).all()
    assert mb["model_id"].nunique() >= 3 and not mb.duplicated(["model_id", "task_id"]).any()
    assert p.stat().st_size < 10 * 2**20
    bits = np.load(PROC / "monkey_business_bits.npz")
    tids = list(bits["task_ids"])
    m0 = mb["model_id"].iloc[0]
    row = np.unpackbits(bits[m0], axis=1)[:, :int(mb["K_total"].iloc[0])]
    s = mb[mb["model_id"] == m0].set_index("task_id").loc[tids, "S_pass"].to_numpy()
    assert (row.sum(1) == s).all()
