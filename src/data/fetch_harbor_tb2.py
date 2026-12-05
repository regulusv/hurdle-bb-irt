"""Fetch Terminal-Bench 2.0 leaderboard metadata from Hugging Face (Harbor).

Stage 1 (raw, cached under data/raw/harbor/):
  * submission list from `harborframework/terminal-bench-2-leaderboard`
  * per submission: metadata.yaml + directory listing
  * per job dir: job-level result.json + config.json + trial-dir listing
  * per-trial result.json ONLY when a job has no job-level result.json
    (fallback; small files, no trajectories / logs are downloaded)

Stage 2 (parse): builds the trial-level table (one row per Harbor trial) with
  survival / solve indicators, written to data/interim/harbor_trials_raw.parquet.
  Alias normalization, 2-core flags and cost columns are added by
  graph_audit.py / join_cost.py.

Usage:
  .venv/bin/python -m src.data.fetch_harbor_tb2 [--refresh]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import sys
import time
from pathlib import Path
from urllib.parse import quote

import requests

REPO = "harborframework/terminal-bench-2-leaderboard"
API_TREE = f"https://huggingface.co/api/datasets/{REPO}/tree/main/"
RESOLVE = f"https://huggingface.co/datasets/{REPO}/resolve/main/"
SUB_ROOT = "submissions/terminal-bench/2.0"

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "harbor"
INTERIM = ROOT / "data" / "interim"

_session = requests.Session()


def _get(url: str, *, retries: int = 8) -> requests.Response:
    delay = 2.0
    for attempt in range(retries):
        try:
            r = _session.get(url, timeout=120)
        except requests.RequestException:
            time.sleep(delay)
            delay = min(delay * 2, 120)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            ra = r.headers.get("Retry-After")
            time.sleep(float(ra) if ra and ra.isdigit() else delay)
            delay = min(delay * 2, 120)
            continue
        return r
    raise RuntimeError(f"GET failed after {retries} retries: {url}")


def list_tree(path: str) -> list[dict]:
    """Non-recursive listing of `path` (handles HF cursor pagination)."""
    url = API_TREE + quote(path)
    out: list[dict] = []
    while url:
        r = _get(url)
        r.raise_for_status()
        out.extend(r.json())
        nxt = r.links.get("next", {}).get("url")
        url = nxt
    return out


def fetch_file(path: str, dest: Path, refresh: bool = False) -> bool:
    if dest.exists() and not refresh:
        return True
    r = _get(RESOLVE + quote(path))
    if r.status_code == 404:
        return False
    r.raise_for_status()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(r.content)
    tmp.replace(dest)
    return True


def cached_tree(path: str, dest: Path, refresh: bool = False) -> list[dict]:
    if dest.exists() and not refresh:
        return json.loads(dest.read_text())
    items = list_tree(path)
    slim = [{"type": x["type"], "path": x["path"], "size": x.get("size")} for x in items]
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(slim))
    return slim


def _is_trial_dir(name: str) -> bool:
    # Harbor trial dirs look like `<task>__<7-char hash>`.
    return bool(re.match(r"^.+__[A-Za-z0-9]{7}$", name))


def discover_jobs(sub: str, refresh: bool) -> list[str]:
    """Return job-dir paths (relative to SUB_ROOT/sub) for one submission."""
    sub_dir = RAW / sub
    top = cached_tree(f"{SUB_ROOT}/{sub}", sub_dir / "_tree.json", refresh)
    jobs: list[str] = []

    def visit(rel: str, items: list[dict], depth: int) -> None:
        names = {x["path"].split("/")[-1]: x for x in items}
        dirs = [n for n, x in names.items() if x["type"] == "directory"]
        trial_dirs = [d for d in dirs if _is_trial_dir(d)]
        if "result.json" in names and (trial_dirs or "config.json" in names):
            jobs.append(rel)
            return
        if trial_dirs and len(trial_dirs) >= max(1, len(dirs) // 2):
            jobs.append(rel)  # job without job-level result.json
            return
        if depth >= 3:
            return
        for d in dirs:
            crel = f"{rel}/{d}" if rel else d
            citems = cached_tree(
                f"{SUB_ROOT}/{sub}/{crel}", sub_dir / crel / "_tree.json", refresh
            )
            visit(crel, citems, depth + 1)

    visit("", top, 0)
    return jobs


def fetch_submission(sub: str, refresh: bool = False) -> dict:
    sub_dir = RAW / sub
    fetch_file(f"{SUB_ROOT}/{sub}/metadata.yaml", sub_dir / "metadata.yaml", refresh)
    jobs = discover_jobs(sub, refresh)
    info = {"submission_id": sub, "jobs": []}
    for job in jobs:
        jdir = sub_dir / job
        items = cached_tree(f"{SUB_ROOT}/{sub}/{job}", jdir / "_tree.json", refresh)
        names = {x["path"].split("/")[-1]: x for x in items}
        has_res = "result.json" in names and fetch_file(
            f"{SUB_ROOT}/{sub}/{job}/result.json", jdir / "result.json", refresh)
        if has_res:
            # Only Harbor-style job results carry per-trial reward/exception
            # stats. Others (e.g. custom summaries) need per-trial result.json.
            try:
                jr = json.loads((jdir / "result.json").read_text())
                has_res = bool(jr.get("stats", {}).get("evals"))
            except (ValueError, AttributeError):
                has_res = False
        if "config.json" in names:
            fetch_file(f"{SUB_ROOT}/{sub}/{job}/config.json", jdir / "config.json", refresh)
        trial_dirs = sorted(
            n for n, x in names.items() if x["type"] == "directory" and _is_trial_dir(n))
        info["jobs"].append({"job": job, "has_job_result": bool(has_res),
                             "n_trial_dirs": len(trial_dirs)})
    return info


def fetch_trial_results(sub: str, job: str, refresh: bool = False) -> int:
    """Download per-trial result.json + config.json for one job (fallback/metadata)."""
    jdir = RAW / sub / job
    items = json.loads((jdir / "_tree.json").read_text())
    trial_dirs = sorted(x["path"].split("/")[-1] for x in items
                        if x["type"] == "directory" and _is_trial_dir(x["path"].split("/")[-1]))
    n = 0
    for t in trial_dirs:
        ok = fetch_file(f"{SUB_ROOT}/{sub}/{job}/{t}/result.json",
                        jdir / "trials" / t / "result.json", refresh)
        n += int(ok)
    return n


def stage_raw(refresh: bool = False, workers: int = 6) -> list[dict]:
    RAW.mkdir(parents=True, exist_ok=True)
    top = cached_tree(SUB_ROOT, RAW / "_submissions_tree.json", refresh)
    subs = sorted(x["path"].split("/")[-1] for x in top if x["type"] == "directory")
    infos: list[dict] = []
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(fetch_submission, s, refresh): s for s in subs}
        for f in cf.as_completed(futs):
            info = f.result()
            infos.append(info)
            print(f"[raw] {info['submission_id']}: {len(info['jobs'])} jobs", flush=True)
    infos.sort(key=lambda d: d["submission_id"])
    # Fallback: per-trial result.json for jobs without a job-level result.json.
    todo = [(i["submission_id"], j["job"]) for i in infos for j in i["jobs"]
            if not j["has_job_result"]]
    with cf.ThreadPoolExecutor(workers) as ex:
        for (s, j), n in zip(todo, ex.map(lambda sj: fetch_trial_results(*sj, refresh), todo)):
            print(f"[raw-fallback] {s}/{j}: {n} trial result.json", flush=True)
    (RAW / "_manifest.json").write_text(json.dumps(infos, indent=1))
    return infos


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--raw-only", action="store_true")
    args = ap.parse_args(argv)
    stage_raw(args.refresh)
    if not args.raw_only:
        from src.data import parse_harbor  # local import: needs pandas
        parse_harbor.main()


if __name__ == "__main__":
    main()
