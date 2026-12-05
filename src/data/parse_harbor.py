"""Parse cached Harbor TB2 job results into a trial-level interim table.

Input : data/raw/harbor/ (written by fetch_harbor_tb2.stage_raw)
Output: data/interim/harbor_trials_raw.parquet  (one row per Harbor trial)
        data/interim/harbor_jobs.parquet        (one row per job x eval, Gate 1A ledger)

Conventions (verified on the raw data, see phase1_audit_summary.json):
  * A job's trial universe U is reward_stats U exception_stats. Trials that hit
    an infra error before the verifier ran (e.g. DaytonaError) appear only in
    exception_stats; the official leaderboard mean counts them as 0, i.e.
    mean == #(reward==1) / |U|.
  * Some trials hit AgentTimeoutError (or another exception) yet the verifier
    still ran and returned reward 1.0 ("benign exception"). The official mean
    counts them as solved. We keep Y_raw = 1 for them, record the exception in
    `exc_type_any`, and set Z_survive = 1 so the identity Z=0 => Y=0 holds
    exactly. Z_survive = 0 iff the trial is in exception_stats AND reward != 1.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "harbor"
INTERIM = ROOT / "data" / "interim"

# --- exception taxonomy -----------------------------------------------------
_EXO_PATTERNS = [
    r"^Sandbox", r"^EnvironmentStart", r"^Environment", r"^Daytona", r"^Docker",
    r"^Modal", r"ApiError$", r"APIError$", r"APIConnection", r"^RateLimit",
    r"^InternalServerError$", r"^ServiceUnavailable", r"^BadRequestError$",
    r"^AuthenticationError$", r"^PermissionDenied", r"^DownloadVerifierDir",
    r"^AgentSetupTimeout", r"^UploadError", r"^Overloaded", r"^Timeout$",
    r"^ConnectionError$",
]
_ENDO_PATTERNS = [
    r"^AgentTimeoutError$", r"^ContextWindowExceeded", r"^ContextLengthExceeded",
    r"^OutputLengthExceeded", r"^Verifier", r"^RewardFile", r"^NonZeroAgentExitCode",
    r"^MaxTurns", r"^MaxSteps",
]


def exc_category(exc: str) -> str:
    """Coarse category used for reporting.  '' for no exception."""
    if not exc:
        return ""
    if exc == "AgentTimeoutError":
        return "agent_timeout"
    if re.search(r"ContextWindow|ContextLength|OutputLength", exc):
        return "context_limit"
    if re.search(r"^Verifier|^RewardFile", exc):
        return "verifier"
    if re.search(r"^NonZeroAgentExitCode|^MaxTurns|^MaxSteps", exc):
        return "agent_exit"
    if re.search(r"^Sandbox|^Environment|^Daytona|^Docker|^Modal|^DownloadVerifierDir|^Upload", exc):
        return "sandbox_infra"
    if re.search(r"^AgentSetupTimeout", exc):
        return "agent_setup"
    if re.search(r"ApiError$|APIError$|APIConnection|^RateLimit|^InternalServerError$|"
                 r"^ServiceUnavailable|^BadRequestError$|^AuthenticationError$|^Overloaded|"
                 r"^ConnectionError$", exc):
        return "api"
    return "other"  # e.g. RuntimeError (unspecified harness crash)


def exc_is_exogenous(exc: str) -> bool:
    """True for infra / API / sandbox-start errors, False otherwise.

    Follows the shared schema contract: Sandbox*, EnvironmentStart*, ApiError,
    RateLimit* (and the analogous Daytona / provider-API errors) are exogenous;
    AgentTimeoutError, ContextWindowExceededError, verifier errors and
    unspecified harness crashes (RuntimeError) are not.
    """
    return exc_category(exc) in {"sandbox_infra", "agent_setup", "api"}


# --- helpers ----------------------------------------------------------------
def _read_json(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def _task_of(trial_name: str) -> str:
    return canon_task(trial_name.rsplit("__", 1)[0])


# The newer Harbor registry ('terminal-bench/terminal-bench-2') spells one task
# with '-' instead of '.'; same task, same checksum family. Map it back.
_TASK_ALIASES = {"install-windows-3-11": "install-windows-3.11"}


def canon_task(task: str) -> str:
    return _TASK_ALIASES.get(task, task)


def _trial_dirs(sub: str, job: str) -> set[str]:
    p = RAW / sub / job / "_tree.json"
    if not p.exists():
        return set()
    return {x["path"].split("/")[-1] for x in json.loads(p.read_text()) if x["type"] == "directory"}


def _parse_eval_key(key: str) -> tuple[str, str | None, str]:
    """'<agent>__<model>__<dataset>' or '<agent>__<dataset>'."""
    parts = key.split("__")
    if len(parts) >= 3:
        return parts[0], "__".join(parts[1:-1]), parts[-1]
    if len(parts) == 2:
        return parts[0], None, parts[1]
    return key, None, ""


def _dataset_of(cfg: dict | None) -> tuple[str, str]:
    if not cfg:
        return "", ""
    ds = (cfg.get("datasets") or [{}])[0]
    return str(ds.get("name") or ""), str(ds.get("version") or "")


def _cfg_models(cfg: dict | None) -> list[str]:
    if not cfg:
        return []
    return [a.get("model_name") for a in cfg.get("agents", []) if a.get("model_name")]


def _cfg_agents(cfg: dict | None) -> list[str]:
    if not cfg:
        return []
    return [a.get("name") or a.get("import_path") or "" for a in cfg.get("agents", [])]


def _is_tb20(ds_name: str, ds_version: str, eval_dataset: str) -> bool:
    s = " ".join([ds_name, ds_version, eval_dataset]).lower()
    if re.search(r"2[-.]1|2-1\b|terminal-bench-2-1|2\.1", s):
        return False
    return True


def parse_job_stats(sub: str, job: str, res: dict, cfg: dict | None) -> tuple[list[dict], list[dict]]:
    rows, ledger = [], []
    ds_name, ds_ver = _dataset_of(cfg)
    cfg_models = _cfg_models(cfg)
    cfg_agents = _cfg_agents(cfg)
    for key, ev in res["stats"]["evals"].items():
        agent_k, model_k, ds_k = _parse_eval_key(key)
        rewards: dict[str, float] = {}
        for _rk, by_val in (ev.get("reward_stats") or {}).items():
            for val, trials in by_val.items():
                for t in trials:
                    rewards[t] = float(val)
        excs: dict[str, str] = {}
        for exc, trials in (ev.get("exception_stats") or {}).items():
            for t in trials:
                excs[t] = exc
        # Harbor retries some errored attempts: the failed attempt stays in
        # exception_stats but has no trial directory and is NOT counted in the
        # official n_trials / mean. Drop those (counted in the ledger), but only
        # when that exactly reconciles |U| with the official n_trials (a crashed
        # trial can also lack a directory because git stores no empty dirs).
        n_off = res["stats"].get("n_trials") or res.get("n_total_trials")
        if len(res["stats"]["evals"]) > 1:
            n_off = ev.get("n_trials")
        dirs = _trial_dirs(sub, job)
        retried = sorted(t for t in excs if t not in rewards and dirs and t not in dirs)
        n_full = len(set(rewards) | set(excs))
        if not (n_off and n_full > n_off and n_full - len(retried) == n_off):
            retried = []
        for t in retried:
            excs.pop(t)
        universe = sorted(set(rewards) | set(excs))
        n1 = sum(1 for t in universe if rewards.get(t) == 1.0)
        metrics = ev.get("metrics") or []
        mean_off = metrics[0].get("mean") if metrics and isinstance(metrics[0], dict) else None
        ledger.append(dict(
            submission_id=sub, job=job, eval_key=key, source="job_stats",
            n_total_trials_official=n_off, n_universe=len(universe),
            n_reward=len(rewards), n_exc=len(excs), n_reward1=n1,
            n_retried_away=len(retried),
            n_retried_away_by_exc=json.dumps(
                {e: sum(1 for t in retried if (ev.get("exception_stats") or {}).get(e) and t in ev["exception_stats"][e])
                 for e in (ev.get("exception_stats") or {})}),
            n_reward0=sum(1 for t in universe if rewards.get(t) != 1.0),
            mean_official=mean_off, mean_recomputed=n1 / len(universe) if universe else float("nan"),
            dataset_name=ds_name, dataset_version=ds_ver, eval_dataset=ds_k,
            is_tb20=_is_tb20(ds_name, ds_ver, ds_k),
        ))
        model_cfg = model_k or (cfg_models[0] if len(cfg_models) == 1 else "|".join(cfg_models))
        for t in universe:
            r = rewards.get(t, float("nan"))
            e = excs.get(t, "")
            rows.append(dict(
                submission_id=sub, job=job, job_started_at=res.get("started_at") or "",
                eval_key=key, agent_eval=agent_k, model_eval=model_k or "",
                model_cfg=model_cfg or "", agent_cfg="|".join(cfg_agents),
                dataset_name=ds_name, dataset_version=ds_ver, eval_dataset=ds_k,
                is_tb20=_is_tb20(ds_name, ds_ver, ds_k),
                trial_name=t, task_id=_task_of(t), reward=r,
                in_reward_stats=t in rewards, exc_type_any=e,
                trial_started_at="", trial_n_input_tokens=float("nan"),
                trial_n_output_tokens=float("nan"), trial_cost_usd=float("nan"),
                trial_duration_seconds=float("nan"),
            ))
    return rows, ledger


def _dur(a: str | None, b: str | None) -> float:
    if not a or not b:
        return float("nan")
    try:
        return (pd.Timestamp(b) - pd.Timestamp(a)).total_seconds()
    except (ValueError, TypeError):
        return float("nan")


def parse_job_trials(sub: str, job: str, res: dict | None, cfg: dict | None) -> tuple[list[dict], list[dict]]:
    """Fallback for jobs without Harbor job-level stats: per-trial result.json."""
    jdir = RAW / sub / job / "trials"
    rows = []
    ds_name, ds_ver = _dataset_of(cfg)
    cfg_models = _cfg_models(cfg)
    for p in sorted(jdir.glob("*/result.json")):
        tr = json.loads(p.read_text())
        t = tr["trial_name"]
        vr = tr.get("verifier_result") or {}
        rw = (vr.get("rewards") or {}).get("reward") if vr else None
        ei = tr.get("exception_info") or {}
        ar = tr.get("agent_result") or {}
        mi = (tr.get("agent_info") or {}).get("model_info") or {}
        rows.append(dict(
            submission_id=sub, job=job, job_started_at=(res or {}).get("started_at") or "",
            eval_key="", agent_eval=(tr.get("agent_info") or {}).get("name") or "",
            model_eval=mi.get("name") or "",
            model_cfg=cfg_models[0] if cfg_models else "", agent_cfg="|".join(_cfg_agents(cfg)),
            dataset_name=ds_name, dataset_version=ds_ver, eval_dataset="",
            is_tb20=_is_tb20(ds_name, ds_ver, ""),
            trial_name=t, task_id=canon_task(tr.get("task_name") or _task_of(t)),
            reward=float(rw) if rw is not None else float("nan"),
            in_reward_stats=rw is not None, exc_type_any=ei.get("exception_type") or "",
            trial_started_at=tr.get("started_at") or "",
            trial_n_input_tokens=float(ar["n_input_tokens"]) if ar.get("n_input_tokens") is not None else float("nan"),
            trial_n_output_tokens=float(ar["n_output_tokens"]) if ar.get("n_output_tokens") is not None else float("nan"),
            trial_cost_usd=float(ar["cost_usd"]) if ar.get("cost_usd") is not None else float("nan"),
            trial_duration_seconds=_dur(tr.get("started_at"), tr.get("finished_at")),
        ))
    n1 = sum(1 for r in rows if r["reward"] == 1.0)
    summ = (res or {}).get("result") or {}
    ledger = [dict(
        submission_id=sub, job=job, eval_key="", source="trial_results",
        n_total_trials_official=summ.get("total_trials"), n_universe=len(rows),
        n_reward=sum(r["in_reward_stats"] for r in rows),
        n_exc=sum(bool(r["exc_type_any"]) for r in rows), n_reward1=n1,
        n_reward0=len(rows) - n1,
        mean_official=(summ["trial_pass_count"] / summ["total_trials"]) if summ.get("total_trials") else None,
        mean_recomputed=n1 / len(rows) if rows else float("nan"),
        dataset_name=ds_name, dataset_version=ds_ver, eval_dataset="",
        is_tb20=_is_tb20(ds_name, ds_ver, ""),
        official_trial_pass_count=summ.get("trial_pass_count"),
        official_trial_fail_count=summ.get("trial_fail_count"),
        official_trial_error_count=summ.get("trial_error_count"),
    )]
    return rows, ledger


def build() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    man = json.loads((RAW / "_manifest.json").read_text())
    rows, ledger, subs = [], [], []
    for s in man:
        sub = s["submission_id"]
        md = yaml.safe_load((RAW / sub / "metadata.yaml").read_text()) if (RAW / sub / "metadata.yaml").exists() else {}
        md = md or {}
        subs.append(dict(
            submission_id=sub,
            agent_display_name=str(md.get("agent_display_name") or ""),
            agent_org_display_name=str(md.get("agent_org_display_name") or ""),
            agent_url=str(md.get("agent_url") or ""),
            md_model_names="|".join(str(m.get("model_name")) for m in md.get("models", []) or []),
            md_model_display="|".join(str(m.get("model_display_name")) for m in md.get("models", []) or []),
            n_md_models=len(md.get("models", []) or []),
            has_metadata=bool(md),
        ))
        for j in s["jobs"]:
            jdir = RAW / sub / j["job"]
            res = _read_json(jdir / "result.json")
            cfg = _read_json(jdir / "config.json")
            if j["has_job_result"]:
                r, l = parse_job_stats(sub, j["job"], res, cfg)
            else:
                r, l = parse_job_trials(sub, j["job"], res, cfg)
            rows += r
            ledger += l
    trials = pd.DataFrame(rows)
    # Raw outcome / survival / solve per the schema contract.
    trials["Y_raw"] = (trials["reward"] == 1.0).astype("int64")
    trials["exc_any"] = trials["exc_type_any"] != ""
    trials["benign_exception"] = trials["exc_any"] & (trials["Y_raw"] == 1)
    trials["Z_survive"] = (~(trials["exc_any"] & (trials["Y_raw"] == 0))).astype("int64")
    trials["exc_type"] = trials["exc_type_any"].where(trials["Z_survive"] == 0, "")
    trials["exc_category"] = trials["exc_type"].map(exc_category)
    trials["exc_is_exogenous"] = trials["exc_type"].map(exc_is_exogenous).astype(bool)
    trials["W_solve"] = trials["Y_raw"].where(trials["Z_survive"] == 1, -1).astype("int64")
    trials["z_source"] = "harbor_exception_stats"
    return trials, pd.DataFrame(ledger), pd.DataFrame(subs)


def main() -> None:
    INTERIM.mkdir(parents=True, exist_ok=True)
    trials, ledger, subs = build()
    trials.to_parquet(INTERIM / "harbor_trials_raw.parquet", index=False)
    ledger.to_parquet(INTERIM / "harbor_jobs.parquet", index=False)
    subs.to_parquet(INTERIM / "harbor_submissions.parquet", index=False)
    print(f"[parse] {len(trials)} trials, {len(ledger)} job-evals, {len(subs)} submissions")


if __name__ == "__main__":
    main()
