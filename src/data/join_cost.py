"""Join per-trial cost / tokens / timing and augment the Harbor panel.

Sources
  * yoonholee/terminalbench-trajectories (HF parquet). We read ONLY the
    metadata columns through HfFileSystem + pyarrow column projection, so the
    multi-GB `steps` traces are never downloaded.
  * terminal-bench-2 task.toml files (agent / verifier timeouts, difficulty).
  * A public API price table (USD per 1M tokens) for fallback cost imputation.

Outputs
  data/interim/trials_joined.parquet   Harbor trials + cost columns +
                                       yoonholee-only (agent, model) pairs.
  data/processed/tasks_tb2.parquet     task metadata (89 tasks).

Yoonholee-only pairs carry no exception_stats. On the 20 Harbor submissions
that also appear in yoonholee we verified (see audit summary) that yoonholee
keeps exactly the Harbor reward_stats trials and drops trials that crashed
before the verifier ran. For yoonholee-only pairs we therefore
  * add one Z=0 row per missing trial slot in a (pair, task) cell with fewer
    than 5 rows (exc_type 'MissingTrialInferred', exogenous), and
  * mark a recorded trial as AgentTimeoutError (Z=0 unless reward==1) when its
    duration exceeds the task agent timeout; this rule is validated against the
    true Harbor exception labels on the overlapping submissions.
These rows carry z_source='yoonholee_inferred'.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import re
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from src.data import aliases

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"

YH_REPO = "datasets/yoonholee/terminalbench-trajectories"
YH_COLS = ["task_name", "agent", "model", "reward", "duration_seconds", "input_tokens",
           "output_tokens", "cache_tokens", "cost_cents", "trial_name", "trial_id",
           "started_at", "ended_at"]
YH_CACHE = RAW / "yoonholee" / "terminalbench_trajectories_meta.parquet"

TB2_COMMIT = "69671fbaac6d67a7ef0dfec016cc38a64ef7a77c"
TB2_RAW = f"https://raw.githubusercontent.com/laude-institute/terminal-bench-2/{TB2_COMMIT}"

# Public list prices, USD per 1M tokens (input, output), as published by the
# providers at the time of the runs. Used ONLY when the trial has token counts
# but no logged cost. Keys are canonical model_id values (see aliases.py).
PRICE_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-opus-4.1": (15.0, 75.0),
    "claude-opus-4.5": (5.0, 25.0),
    "claude-opus-4.6": (5.0, 25.0),
    "claude-opus-4.7": (5.0, 25.0),
    "claude-sonnet-4.5": (3.0, 15.0),
    "claude-sonnet-4.6": (3.0, 15.0),
    "claude-haiku-4.5": (1.0, 5.0),
    "gpt-5": (1.25, 10.0),
    "gpt-5-codex": (1.25, 10.0),
    "gpt-5-mini": (0.25, 2.0),
    "gpt-5-nano": (0.05, 0.4),
    "gpt-5.1": (1.25, 10.0),
    "gpt-5.1-codex": (1.25, 10.0),
    "gpt-5.1-codex-max": (1.25, 10.0),
    "gpt-5.1-codex-mini": (0.25, 2.0),
    "gpt-5.2": (1.75, 14.0),
    "gpt-5.2-codex": (1.75, 14.0),
    "gpt-5.3-codex": (1.75, 14.0),
    "gpt-5.4": (2.5, 15.0),
    "gpt-5.5": (2.5, 15.0),
    "gpt-oss-120b": (0.15, 0.6),
    "gpt-oss-20b": (0.05, 0.2),
    "gemini-2.5-pro": (1.25, 10.0),
    "gemini-2.5-flash": (0.3, 2.5),
    "gemini-3-pro-preview": (2.0, 12.0),
    "gemini-3.1-pro-preview": (2.0, 12.0),
    "gemini-3-flash-preview": (0.5, 3.0),
    "grok-4": (3.0, 15.0),
    "grok-code-fast-1": (0.2, 1.5),
    "glm-4.6": (0.6, 2.2),
    "glm-4.7": (0.6, 2.2),
    "glm-5": (1.0, 3.2),
    "kimi-k2-instruct-0905": (1.0, 3.0),
    "kimi-k2-thinking": (0.6, 2.5),
    "kimi-k2.5": (0.6, 3.0),
    "minimax-m2": (0.3, 1.2),
    "minimax-m2.1": (0.3, 1.2),
    "minimax-m2.5": (0.3, 1.2),
    "minimax-m2.7": (0.3, 1.2),
    "deepseek-v3.2": (0.28, 0.42),
    "qwen3-coder-480b-a35b": (2.0, 2.0),
}


# --- sources ----------------------------------------------------------------
def load_yoonholee(refresh: bool = False) -> pd.DataFrame:
    if YH_CACHE.exists() and not refresh:
        return pd.read_parquet(YH_CACHE)
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    files = sorted(f for f in fs.ls(f"{YH_REPO}/data", detail=False) if f.endswith(".parquet"))
    parts = []
    for f in files:
        with fs.open(f, "rb", block_size=2**20) as fh:
            parts.append(pq.ParquetFile(fh).read(columns=YH_COLS).to_pandas())
    df = pd.concat(parts, ignore_index=True)
    YH_CACHE.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(YH_CACHE, index=False)
    return df


def load_tasks(task_ids: list[str], refresh: bool = False) -> pd.DataFrame:
    out_dir = RAW / "tb2_tasks"
    out_dir.mkdir(parents=True, exist_ok=True)

    def one(task: str) -> dict:
        p = out_dir / f"{task}.toml"
        if not p.exists() or refresh:
            r = requests.get(f"{TB2_RAW}/{task}/task.toml", timeout=60)
            r.raise_for_status()
            p.write_text(r.text)
        d = tomllib.loads(p.read_text())
        md = d.get("metadata", {})
        return dict(
            task_id=task,
            agent_timeout_sec=float(d.get("agent", {}).get("timeout_sec", np.nan)),
            verifier_timeout_sec=float(d.get("verifier", {}).get("timeout_sec", np.nan)),
            difficulty=str(md.get("difficulty", "")),
            category=str(md.get("category", "")),
            expert_time_estimate_min=float(md.get("expert_time_estimate_min", np.nan) or np.nan),
        )

    with cf.ThreadPoolExecutor(8) as ex:
        rows = list(ex.map(one, sorted(task_ids)))
    return pd.DataFrame(rows)


# --- Harbor <-> yoonholee join ----------------------------------------------
def _yh_prepare(yh: pd.DataFrame) -> pd.DataFrame:
    yh = yh.copy()
    # 11 (agent, model) pairs list every trial twice: one full row and one copy
    # with empty trial_id / started_at but identical reward, duration and cost.
    # Keep one row per (agent, model, trial_name), preferring the full row.
    yh["_full"] = (yh["trial_id"].fillna("") != "").astype(int)
    yh = (yh.sort_values("_full", ascending=False, kind="mergesort")
            .drop_duplicates(["agent", "model", "trial_name", "task_name"], keep="first")
            .drop(columns="_full").sort_index())
    yh["harness_id"] = yh["agent"].map(aliases.canon_harness_yh)
    yh["model_id"] = yh["model"].map(aliases.canon_model)
    # cost_cents == 0 with no token info is a missing value, not a free run.
    zero_nodata = (yh["cost_cents"] == 0) & yh["input_tokens"].isna()
    yh.loc[zero_nodata, "cost_cents"] = np.nan
    return yh


def join_harbor(trials: pd.DataFrame, yh: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Attach yoonholee metadata to Harbor trials by trial_name (+ task)."""
    keep = ["trial_name", "task_name", "agent", "model", "model_id", "reward", "duration_seconds",
            "input_tokens", "output_tokens", "cost_cents", "started_at", "ended_at"]
    y = yh[keep].rename(columns={"reward": "yh_reward", "agent": "yh_agent", "model": "yh_model",
                                 "model_id": "yh_model_id"})
    m = trials.merge(y, left_on=["trial_name", "task_id"], right_on=["trial_name", "task_name"],
                     how="left")
    # trial_name collisions across runs: keep the candidate whose canonical
    # model matches the Harbor model_id (then the one whose reward matches).
    m["_ok_model"] = (m["yh_model_id"] == m["model_id"]).astype(int)
    m["_ok_rew"] = (m["yh_reward"] == m["Y_raw"]).astype(int)
    m = (m.sort_values(["_ok_model", "_ok_rew"], ascending=False)
          .drop_duplicates(subset=["submission_id", "job", "trial_name"], keep="first"))
    bad = m["yh_model_id"].notna() & (m["_ok_model"] == 0)
    stats = {"n_harbor_trials": int(len(trials)),
             "n_matched": int(m["yh_model_id"].notna().sum()),
             "n_matched_model_mismatch_dropped": int(bad.sum())}
    m.loc[bad, ["yh_reward", "duration_seconds", "input_tokens", "output_tokens",
                "cost_cents", "started_at", "ended_at", "yh_agent", "yh_model"]] = np.nan
    m = m.drop(columns=["_ok_model", "_ok_rew", "task_name", "yh_model_id"])
    matched = m["yh_reward"].notna()
    stats["n_matched_reward_agree"] = int((m.loc[matched, "yh_reward"] == m.loc[matched, "Y_raw"]).sum())
    stats["n_matched_final"] = int(matched.sum())
    return m, stats


def validate_yh_drop_rule(m: pd.DataFrame) -> dict:
    """On Harbor submissions present in yoonholee: which trials does yoonholee keep?"""
    subs = m.loc[m["yh_reward"].notna(), "submission_id"].unique()
    s = m[m["submission_id"].isin(subs)]
    kept = s["yh_reward"].notna()
    return {
        "n_overlap_submissions": int(len(subs)),
        "n_trials": int(len(s)),
        "kept_given_in_reward_stats": float(kept[s["in_reward_stats"]].mean()),
        "kept_given_not_in_reward_stats": float(kept[~s["in_reward_stats"]].mean()) if (~s["in_reward_stats"]).any() else None,
        "n_not_in_reward_stats": int((~s["in_reward_stats"]).sum()),
    }


def validate_timeout_rule(m: pd.DataFrame, tasks: pd.DataFrame, factor: float) -> dict:
    s = m[m["yh_reward"].notna() & m["duration_seconds"].notna()].merge(
        tasks[["task_id", "agent_timeout_sec"]], on="task_id", how="left")
    pred = s["duration_seconds"] >= factor * s["agent_timeout_sec"]
    true = s["exc_type_any"] == "AgentTimeoutError"
    tp = int((pred & true).sum()); fp = int((pred & ~true).sum())
    fn = int((~pred & true).sum()); tn = int((~pred & ~true).sum())
    # Effect on Z (what the hurdle model sees): Z=0 iff timeout and reward != 1.
    z_pred = ~(pred & (s["Y_raw"] == 0))
    z_true = s["Z_survive"] == 1
    return {"factor": factor, "n": int(len(s)), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn),
            "z_accuracy": float((z_pred == z_true).mean()),
            "true_abort_rate": float(1 - z_true.mean()), "pred_abort_rate": float(1 - z_pred.mean())}


# --- yoonholee-only augmentation -------------------------------------------
def yoonholee_only(yh: pd.DataFrame, harbor_trials: pd.DataFrame, tasks: pd.DataFrame,
                   factor: float, k_nominal: int = 5) -> pd.DataFrame:
    """Trials for (agent, model) pairs whose trials are absent from Harbor."""
    in_harbor = set(harbor_trials["trial_name"] + "|" + harbor_trials["task_id"])
    yh = yh.copy()
    yh["_key"] = yh["trial_name"] + "|" + yh["task_name"]
    yh["pair"] = yh["agent"] + "@@" + yh["model"]
    pair_overlap = yh.groupby("pair")["_key"].apply(lambda s: s.isin(in_harbor).mean())
    only_pairs = pair_overlap[pair_overlap == 0].index
    y = yh[yh["pair"].isin(only_pairs)].merge(
        tasks[["task_id", "agent_timeout_sec"]], left_on="task_name", right_on="task_id", how="left")
    y["Y_raw"] = (y["reward"] == 1).astype("int64")
    timeout = (y["duration_seconds"] >= factor * y["agent_timeout_sec"]).fillna(False)
    y["exc_type_any"] = np.where(timeout, "AgentTimeoutError", "")
    rows = pd.DataFrame({
        "submission_id": "yoonholee::" + y["agent"] + "__" + y["model"],
        "job": "yoonholee", "job_started_at": "", "eval_key": "",
        "agent_eval": y["agent"], "model_eval": y["model"], "model_cfg": y["model"],
        "agent_cfg": y["agent"], "dataset_name": "terminal-bench", "dataset_version": "2.0",
        "eval_dataset": "", "is_tb20": True, "trial_name": y["trial_name"],
        "task_id": y["task_name"], "reward": y["reward"].astype(float),
        "in_reward_stats": True, "exc_type_any": y["exc_type_any"],
        "trial_started_at": "", "trial_n_input_tokens": np.nan, "trial_n_output_tokens": np.nan,
        "trial_cost_usd": np.nan, "trial_duration_seconds": np.nan,
        "Y_raw": y["Y_raw"],
        "yh_reward": y["reward"].astype(float), "yh_agent": y["agent"], "yh_model": y["model"],
        "duration_seconds": y["duration_seconds"], "input_tokens": y["input_tokens"],
        "output_tokens": y["output_tokens"], "cost_cents": y["cost_cents"],
        "started_at": y["started_at"], "ended_at": y["ended_at"],
    })
    # Missing trial slots (crashed before the verifier) -> inferred Z=0 rows.
    cnt = rows.groupby(["submission_id", "task_id"]).size()
    all_tasks = sorted(tasks["task_id"])
    miss = []
    for sub, g in cnt.groupby(level=0):
        per = g.droplevel(0).reindex(all_tasks, fill_value=0)
        first = rows[rows["submission_id"] == sub].iloc[0]
        for task, n in per.items():
            # Only fill up to the nominal K (pairs with K=10 runs are left as is).
            n_target = k_nominal if n <= k_nominal else n
            for j in range(n_target - n):
                miss.append({**{c: first[c] for c in ["submission_id", "job", "agent_eval", "model_eval",
                                                      "model_cfg", "agent_cfg", "yh_agent", "yh_model"]},
                             "task_id": task, "trial_name": f"{task}__MISSING{j}",
                             "reward": np.nan, "in_reward_stats": False,
                             "exc_type_any": "MissingTrialInferred", "Y_raw": 0})
    if miss:
        mdf = pd.DataFrame(miss)
        for c in rows.columns:
            if c not in mdf:
                mdf[c] = rows[c].iloc[0] if c in ("job_started_at", "eval_key", "dataset_name",
                                                  "dataset_version", "eval_dataset", "is_tb20",
                                                  "trial_started_at") else np.nan
        mdf["is_tb20"] = True
        rows = pd.concat([rows, mdf[rows.columns]], ignore_index=True)
    rows["exc_any"] = rows["exc_type_any"] != ""
    rows["benign_exception"] = rows["exc_any"] & (rows["Y_raw"] == 1)
    rows["Z_survive"] = (~(rows["exc_any"] & (rows["Y_raw"] == 0))).astype("int64")
    rows["exc_type"] = rows["exc_type_any"].where(rows["Z_survive"] == 0, "")
    rows["W_solve"] = rows["Y_raw"].where(rows["Z_survive"] == 1, -1).astype("int64")
    rows["z_source"] = "yoonholee_inferred"
    return rows


# --- cost -------------------------------------------------------------------
def _blank_to_nan(s: pd.Series) -> pd.Series:
    s = s.astype(object).where(s.notna(), None)
    return s.map(lambda v: v if isinstance(v, str) and v.strip() else np.nan)


def _job_folder_time(job: pd.Series) -> pd.Series:
    """Harbor job folders are often named 'YYYY-MM-DD__HH-MM-SS'."""
    def one(j):
        m = re.search(r"(\d{4}-\d{2}-\d{2})__(\d{2})-(\d{2})-(\d{2})", str(j))
        if m:
            return f"{m.group(1)}T{m.group(2)}:{m.group(3)}:{m.group(4)}"
        m = re.search(r"(\d{4}-\d{2}-\d{2})", str(j))
        return f"{m.group(1)}T00:00:00" if m else np.nan
    return job.map(one)


def _started_at(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Trial start time with a documented fallback chain (NaN if unknown).

    1 trial_result      Harbor per-trial result.json
    2 yoonholee_trial   yoonholee started_at (many rows are blank)
    3 yoonholee_ended   yoonholee ended_at
    4 job_result        Harbor job-level result.json started_at
    5 job_folder        Harbor job folder name timestamp
    6 pair_median       median known start of the same submission (yoonholee-only pairs)
    """
    cands = [("trial_result", _blank_to_nan(df["trial_started_at"])),
             ("yoonholee_trial", _blank_to_nan(df["started_at"])),
             ("yoonholee_ended", _blank_to_nan(df["ended_at"]) if "ended_at" in df else pd.Series(np.nan, index=df.index)),
             ("job_result", _blank_to_nan(df["job_started_at"])),
             ("job_folder", _job_folder_time(df["job"].where(df["submission_id"].str.startswith("yoonholee::") == False, "")))]
    out = pd.Series(np.nan, index=df.index, dtype=object)
    src = pd.Series("missing", index=df.index, dtype=object)
    for name, c in cands:
        fill = out.isna() & c.notna()
        out[fill] = c[fill]
        src[fill] = name
    ts = pd.to_datetime(out, utc=True, format="mixed", errors="coerce")
    med = ts.groupby(df["submission_id"]).transform("median")
    fill = ts.isna() & med.notna()
    out[fill] = med[fill].dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")
    src[fill] = "pair_median"
    return out, src


def add_cost(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Prefer Harbor per-trial values, then yoonholee.
    df["n_input_tokens"] = df["trial_n_input_tokens"].fillna(df["input_tokens"])
    df["n_output_tokens"] = df["trial_n_output_tokens"].fillna(df["output_tokens"])
    df["duration_seconds"] = df["trial_duration_seconds"].fillna(df["duration_seconds"])
    df["cost_cents_logged"] = (df["trial_cost_usd"] * 100.0).fillna(df["cost_cents"])
    # A few yoonholee rows (mini-swe-agent x grok-4) log negative costs: invalid -> missing.
    df.loc[df["cost_cents_logged"] < 0, "cost_cents_logged"] = np.nan
    df["started_at"], df["started_at_source"] = _started_at(df)
    price_in = df["model_id"].map(lambda m: PRICE_PER_MTOK.get(m, (np.nan, np.nan))[0])
    price_out = df["model_id"].map(lambda m: PRICE_PER_MTOK.get(m, (np.nan, np.nan))[1])
    token_cost = (df["n_input_tokens"] * price_in + df["n_output_tokens"] * price_out) / 1e6
    cost = df["cost_cents_logged"] / 100.0
    imputed = cost.isna()
    df["cost_source"] = np.where(~imputed, "logged", "")
    cost = cost.fillna(token_cost)
    df.loc[imputed & cost.notna(), "cost_source"] = "token_price"
    # No tokens logged: task-median tokens (over trials with logged tokens) x
    # the model's list price. Keeps model and task heterogeneity in the cost.
    tok = df[df["n_input_tokens"].notna() & df["n_output_tokens"].notna()]
    tin = df["task_id"].map(tok.groupby("task_id")["n_input_tokens"].median())
    tout = df["task_id"].map(tok.groupby("task_id")["n_output_tokens"].median())
    task_cost = (tin * price_in + tout * price_out) / 1e6
    need0 = cost.isna()
    cost = cost.where(~need0, task_cost)
    df.loc[need0 & cost.notna(), "cost_source"] = "task_tokens_x_price"
    # Remaining gaps: hierarchical median (pair -> model -> global) of known cost.
    known = df.assign(_c=cost)[cost.notna()]
    pair_med = known.groupby(["model_id", "harness_id"])["_c"].median()
    model_med = known.groupby("model_id")["_c"].median()
    glob_med = float(known["_c"].median()) if len(known) else np.nan
    need = cost.isna()
    pm = pd.Series(list(zip(df["model_id"], df["harness_id"])), index=df.index).map(pair_med)
    cost = cost.where(~need, pm)
    df.loc[need & cost.notna(), "cost_source"] = "pair_median"
    need2 = cost.isna()
    cost = cost.where(~need2, df["model_id"].map(model_med))
    df.loc[need2 & cost.notna(), "cost_source"] = "model_median"
    need3 = cost.isna()
    cost = cost.fillna(glob_med)
    df.loc[need3, "cost_source"] = "global_median"
    df["cost_usd"] = cost.astype(float)
    df["cost_is_imputed"] = df["cost_source"] != "logged"
    return df


def main() -> None:
    trials = pd.read_parquet(INTERIM / "harbor_trials_raw.parquet")
    trials = aliases.add_canonical_ids(trials)
    yh_raw = load_yoonholee()
    yh = _yh_prepare(yh_raw)
    tasks = load_tasks(sorted(set(trials["task_id"]) | set(yh["task_name"])))
    PROCESSED.mkdir(parents=True, exist_ok=True)
    tasks.to_parquet(PROCESSED / "tasks_tb2.parquet", index=False)

    m, jstats = join_harbor(trials, yh)
    drop_rule = validate_yh_drop_rule(m)
    # Pick the timeout factor that maximizes Z accuracy against the true Harbor
    # labels on the overlap (validation only uses Harbor-labelled trials).
    grid = (0.95, 1.0, 1.01, 1.02, 1.03, 1.05)
    trule = {str(f): validate_timeout_rule(m, tasks, f) for f in grid}
    factor = max(grid, key=lambda f: trule[str(f)]["z_accuracy"])
    extra = yoonholee_only(yh, trials, tasks, factor)
    extra = aliases.add_canonical_ids(extra)
    allt = pd.concat([m, extra], ignore_index=True)
    allt = add_cost(allt)
    allt.to_parquet(INTERIM / "trials_joined.parquet", index=False)
    yo = extra[extra["exc_type_any"] != "MissingTrialInferred"]
    report = {"join": jstats, "yoonholee_drop_rule": drop_rule, "timeout_rule": trule,
              "n_yoonholee_rows_raw": int(len(yh_raw)),
              "n_yoonholee_rows_after_dedup": int(len(yh)),
              "timeout_factor_used": factor,
              "yoonholee_only_duration_coverage": float(yo["duration_seconds"].notna().mean()),
              "n_yoonholee_only_trials": int(len(extra)),
              "n_yoonholee_only_pairs": int(extra["submission_id"].nunique()),
              "n_yoonholee_missing_slot_rows": int((extra["exc_type_any"] == "MissingTrialInferred").sum()),
              "cost_source_counts": allt["cost_source"].value_counts().to_dict(),
              "n_tasks": int(len(tasks))}
    (INTERIM / "join_cost_report.json").write_text(json.dumps(report, indent=1, default=float))
    print(json.dumps(report, indent=1, default=float))


if __name__ == "__main__":
    main()
