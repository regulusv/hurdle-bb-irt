#!/usr/bin/env bash
# Phase 5 pilot burn check: 2 models x 2 harnesses x 10 tasks x 3 trials = 120 trials.
#
# PERSONAL COMPUTE ONLY. Run on personal hardware or a personal cloud account
# with personal API keys. Never run on employer machines, shared clusters, or employer
# API quotas. The default mode is a DRY RUN that prints commands and spends $0.
#
# Hard cost guards (Gate 5A):
#   * Abort when cumulative spend exceeds MAX_TOTAL_USD (default 15).
#   * Abort when the running mean cost per trial exceeds MAX_PER_TRIAL_USD
#     (default 0.05) after MIN_TRIALS_FOR_MEAN trials (default 6).
# Spend is read from every finished trial's result.json (cost field if present,
# else tokens x the per-model prices in PRICES_JSON). If neither is readable,
# the script aborts, because it cannot enforce the cap blind.
#
# Usage:
#   bash experiments/harbor_grid/run_pilot_120.sh            # dry run
#   EXECUTE=1 bash experiments/harbor_grid/run_pilot_120.sh  # real (paid) run
#
# Check the installed Harbor CLI flags first: `harbor run --help`. Override the
# flag names below with env vars if your version differs.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/../.." && pwd)"
EXECUTE="${EXECUTE:-0}"
MAX_TOTAL_USD="${MAX_TOTAL_USD:-15}"
MAX_PER_TRIAL_USD="${MAX_PER_TRIAL_USD:-0.05}"
MIN_TRIALS_FOR_MEAN="${MIN_TRIALS_FOR_MEAN:-6}"
N_TRIALS="${N_TRIALS:-3}"
DATASET="${DATASET:-terminal-bench@2.0}"
JOBS_DIR="${JOBS_DIR:-${HERE}/pilot_jobs}"
PRICES_JSON="${PRICES_JSON:-${HERE}/prices_usd_per_mtok.json}"
FLAG_DATASET="${FLAG_DATASET:---dataset}"
FLAG_AGENT="${FLAG_AGENT:---agent}"
FLAG_MODEL="${FLAG_MODEL:---model}"
FLAG_ATTEMPTS="${FLAG_ATTEMPTS:---n-attempts}"
FLAG_TASK="${FLAG_TASK:---task-name}"
FLAG_JOBS_DIR="${FLAG_JOBS_DIR:---jobs-dir}"
PY="${PY:-${ROOT}/.venv/bin/python}"

MODELS=(${PILOT_MODELS:-"deepseek/deepseek-chat" "openai/gpt-5-mini"})
HARNESSES=(${PILOT_HARNESSES:-"terminus-2" "mini-swe-agent"})
TASK_FILE="${TASK_FILE:-${HERE}/tasks_pilot_10.txt}"

if [[ ! -f "${TASK_FILE}" ]]; then
  echo "Missing ${TASK_FILE}. Run: ${PY} ${HERE}/select_30_tasks.py" >&2
  exit 1
fi
mapfile -t TASKS < <(grep -v '^\s*$' "${TASK_FILE}")
TOTAL=$(( ${#MODELS[@]} * ${#HARNESSES[@]} * ${#TASKS[@]} * N_TRIALS ))
echo "Pilot plan: ${#MODELS[@]} models x ${#HARNESSES[@]} harnesses x ${#TASKS[@]} tasks x ${N_TRIALS} trials = ${TOTAL} trials"
echo "Caps: total <= \$${MAX_TOTAL_USD}, mean per trial <= \$${MAX_PER_TRIAL_USD}"
mkdir -p "${JOBS_DIR}"

spend_check() {
  # Prints "<n_trials> <total_usd>" or exits non-zero if spend is unreadable.
  "${PY}" - "${JOBS_DIR}" "${PRICES_JSON}" << 'EOF'
import json, sys
from pathlib import Path
jobs, prices_path = Path(sys.argv[1]), Path(sys.argv[2])
prices = json.loads(prices_path.read_text()) if prices_path.exists() else {}
n, tot, unreadable = 0, 0.0, 0
for rj in jobs.rglob("result.json"):
    try:
        r = json.loads(rj.read_text())
    except Exception:
        continue
    if "trial_name" not in r and "task_name" not in r:
        continue  # job-level summary, not a trial
    ar = r.get("agent_result") or {}
    cost = ar.get("cost_usd", r.get("cost_usd"))
    if cost is None:
        model = (r.get("config", {}).get("agent", {}) or {}).get("model_name", "")
        p = prices.get(model)
        ti, to = ar.get("n_input_tokens"), ar.get("n_output_tokens")
        if p is None or p.get("input") is None or p.get("output") is None or ti is None or to is None:
            unreadable += 1
            continue
        cost = (ti * p["input"] + to * p["output"]) / 1e6
    n += 1
    tot += float(cost)
if unreadable:
    print(f"UNREADABLE {unreadable}", file=sys.stderr)
    sys.exit(3)
print(n, f"{tot:.4f}")
EOF
}

run_one() {
  local model="$1" harness="$2" task="$3"
  local cmd=(harbor run "${FLAG_DATASET}" "${DATASET}" "${FLAG_AGENT}" "${harness}" "${FLAG_MODEL}" "${model}"
             "${FLAG_ATTEMPTS}" "${N_TRIALS}" "${FLAG_TASK}" "${task}" "${FLAG_JOBS_DIR}" "${JOBS_DIR}")
  if [[ "${EXECUTE}" != "1" ]]; then
    echo "[dry-run] ${cmd[*]}"
    return 0
  fi
  "${cmd[@]}"
}

for model in "${MODELS[@]}"; do
  for harness in "${HARNESSES[@]}"; do
    for task in "${TASKS[@]}"; do
      run_one "${model}" "${harness}" "${task}"
      if [[ "${EXECUTE}" == "1" ]]; then
        if ! read -r n tot < <(spend_check); then
          echo "ABORT: cannot read spend from ${JOBS_DIR}; refusing to continue blind." >&2
          exit 2
        fi
        echo "spend so far: ${n} trials, \$${tot}"
        "${PY}" - "${n}" "${tot}" "${MAX_TOTAL_USD}" "${MAX_PER_TRIAL_USD}" "${MIN_TRIALS_FOR_MEAN}" << 'EOF' || exit 2
import sys
n, tot, cap, per, nmin = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
if tot > cap:
    sys.exit(f"ABORT: total spend ${tot:.2f} > cap ${cap:.2f}")
if n >= nmin and tot / n > per:
    sys.exit(f"ABORT: mean ${tot / n:.4f}/trial > ${per:.4f}/trial (Gate 5A). Drop the costliest API or trim tasks.")
EOF
      fi
    done
  done
done
echo "Pilot finished (EXECUTE=${EXECUTE})."
