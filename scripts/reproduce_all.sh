#!/usr/bin/env bash
# One-command CPU reproduction of every CS321M table, figure, and the paper.
#
#   bash scripts/reproduce_all.sh                 # fresh venv + full pipeline
#   REUSE_VENV=1 bash scripts/reproduce_all.sh    # reuse ./.venv (faster)
#   SKIP_PAPER=1 ...                              # skip the LaTeX build
#   RUN_POSTHOC=1 ...                             # also run the post hoc analyses (slow, about 1.5 h)
#
# Stages (each writes JSON / parquet / PDF artifacts under outputs/ or data/):
#   0. Python environment (pinned versions in requirements.txt)
#   1. Phase 1: Harbor TB2 parse + cost join + 2-core audit + Figure 1
#      (uses the cached raw files in data/raw; set REFRESH_RAW=1 to re-download)
#   2. Phase 2: synthetic gates 2A-2D
#   3. Phase 3: holdouts, stratified bounds, cost design, Figures 2-4
#   3P. Opt-in (RUN_POSTHOC=1), post hoc and not pre-registered:
#      src.eval.posthoc_revision (outputs/phase3/posthoc_*.json),
#      src.eval.run_ablation (outputs/phase3/posthoc_ablation*.json), and the
#      pre-spend crossed-grid simulation (outputs/phase5_presim/, both design sets)
#   4. pytest for all phases
#   5. Paper: pdflatex + bibtex, page and warning audit
# All randomness is seeded. Runs on CPU only and spends $0 on APIs.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
START=$(date +%s)
LOG_DIR="${ROOT}/outputs/repro_logs"
mkdir -p "${LOG_DIR}"
WORKERS="${WORKERS:-$(python3 - << 'EOF'
import os
# Each fit peaks at 1-3 GB of RAM, and Phase 2 runs alongside: half the
# cores keeps the machine out of swap and page compaction.
print(max(1, min(24, (os.cpu_count() or 2) // 2)))
EOF
)}"

TIMING_JSON="${TIMING_JSON:-${LOG_DIR}/repro_timing.json}"
STAGE_FILE="$(mktemp)"
LOAD_START="$(cut -d' ' -f1-3 /proc/loadavg)"
HASH_BEFORE="$(mktemp)"
# SHA-256 of the artifacts before the rebuild, to test exact reproduction.
( sha256sum outputs/phase1/*.json outputs/phase2/*.json outputs/phase3/*.json 2>/dev/null || true ) > "${HASH_BEFORE}"
stage() {
  local t=$(($(date +%s) - START))
  echo; echo "=== [${t}s] $*"
  printf '%s\t%s\n' "${t}" "$*" >> "${STAGE_FILE}"
}

# ---------------------------------------------------------------- stage 0
stage "0. Python environment"
if [[ "${REUSE_VENV:-0}" == "1" && -x "${ROOT}/.venv/bin/python" ]]; then
  PY="${ROOT}/.venv/bin/python"
else
  VENV="${VENV:-${ROOT}/.venv_repro}"
  # KEEP_REPRO_VENV=1 keeps an existing clean-room venv (still built only from
  # the pinned list below, never from the shared development .venv).
  if [[ "${KEEP_REPRO_VENV:-0}" != "1" ]]; then
    rm -rf "${VENV}"
  fi
  [[ -x "${VENV}/bin/python" ]] || python3 -m venv --without-pip "${VENV}"
  PY="${VENV}/bin/python"
  if ! "${PY}" -m pip --version > /dev/null 2>&1; then
    # Bootstrap pip from the existing project venv (system python3 may lack ensurepip).
    if [[ -x "${ROOT}/.venv/bin/python" ]]; then
      PIPWHL_DIR="$(mktemp -d)"
      "${ROOT}/.venv/bin/python" -m pip download --no-deps -d "${PIPWHL_DIR}" pip > /dev/null
      "${PY}" "$(ls "${PIPWHL_DIR}"/pip-*.whl)/pip" install --no-index "$(ls "${PIPWHL_DIR}"/pip-*.whl)" > /dev/null
    else
      "${PY}" -m ensurepip --upgrade
    fi
  fi
  "${PY}" -m pip install -q -r "${ROOT}/requirements.txt"
fi
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"${PY}" - << 'EOF'
import numpy, scipy, pandas, torch, matplotlib
print("python ok:", numpy.__version__, scipy.__version__, pandas.__version__, torch.__version__, matplotlib.__version__)
EOF

# ---------------------------------------------------------------- stage 1
stage "1. Phase 1 data pipeline"
if [[ "${REFRESH_RAW:-0}" == "1" ]]; then
  "${PY}" -m src.data.run_phase1 --refresh 2>&1 | tee "${LOG_DIR}/phase1.log"
else
  "${PY}" -m src.data.run_phase1 2>&1 | tee "${LOG_DIR}/phase1.log"
fi

# ---------------------------------------------------------------- stages 2 + 3
# Phase 2 (synthetic gates, NUTS) and Phase 3 (real-data holdouts) are
# independent given the Phase 1 data, so they run concurrently.
stage "2. Phase 2 synthetic gates (background)"
"${PY}" -m src.models.run_phase2 > "${LOG_DIR}/phase2.log" 2>&1 &
P2_PID=$!
stage "3. Phase 3 holdouts, bounds, cost design, figures (${WORKERS} workers)"
"${PY}" -m src.eval.run_phase3 --workers "${WORKERS}" 2>&1 | grep -v -i "warning" | tee "${LOG_DIR}/phase3.log"
stage "   waiting for Phase 2"
wait "${P2_PID}"
tail -3 "${LOG_DIR}/phase2.log"

# ---------------------------------------------------------------- stage 3P (opt-in)
if [[ "${RUN_POSTHOC:-0}" == "1" ]]; then
  stage "3P. Post hoc: significance, RLVR, A/B estimand, bounds fix (${WORKERS} workers)"
  "${PY}" -m src.eval.posthoc_revision --part all --workers "${WORKERS}" 2>&1 | grep -v -i "warning" | tee "${LOG_DIR}/posthoc.log"
  stage "3P. Post hoc: ablation variants (${WORKERS} workers)"
  # Resumes from outputs/phase3/posthoc_ablation_preds.parquet when present (then it only re-analyzes).
  "${PY}" -m src.eval.run_ablation --workers "${WORKERS}" --n-draws 20 2>&1 | grep -v -i "warning" | tee "${LOG_DIR}/ablation.log"
  stage "3P. Pre-spend crossed-grid simulation, both design sets (${WORKERS} workers)"
  "${PY}" experiments/harbor_grid/simulate_crossed_grid.py --workers "${WORKERS}" \
    --designs 6x3x30,6x6x15 --out crossed_grid_eta_recovery.json 2>&1 | tee "${LOG_DIR}/presim.log"
  "${PY}" experiments/harbor_grid/simulate_crossed_grid.py --workers "${WORKERS}" \
    --designs 6x3x89,12x3x30 --out crossed_grid_eta_recovery_larger.json 2>&1 | tee "${LOG_DIR}/presim_larger.log"
fi

# ---------------------------------------------------------------- stage 4
stage "4. pytest"
"${PY}" -m pytest -q -p no:cacheprovider tests/ 2>&1 | tee "${LOG_DIR}/pytest.log"

# ---------------------------------------------------------------- stage 5
if [[ "${SKIP_PAPER:-0}" != "1" ]]; then
  stage "5. Paper build and audit"
  PY="${PY}" bash paper/build.sh 2>&1 | tee "${LOG_DIR}/paper.log"
  "${PY}" paper/tex_to_md.py
fi

stage "done in $(($(date +%s) - START)) s"
HASH_AFTER="$(mktemp)"
( sha256sum outputs/phase1/*.json outputs/phase2/*.json outputs/phase3/*.json 2>/dev/null || true ) > "${HASH_AFTER}"
"${PY}" - "${STAGE_FILE}" "${TIMING_JSON}" "${LOAD_START}" "$(cut -d' ' -f1-3 /proc/loadavg)" "${WORKERS}" "${START}" "$(date +%s)" "${HASH_BEFORE}" "${HASH_AFTER}" << 'EOF'
import json, os, sys, time
rows = [l.rstrip("\n").split("\t", 1) for l in open(sys.argv[1]) if l.strip()]
marks = [{"t_seconds": int(t), "stage": name} for t, name in rows]
out = {
    "total_seconds": marks[-1]["t_seconds"],
    "budget_seconds": 1800,
    "within_budget": marks[-1]["t_seconds"] < 1800,
    "stage_marks": marks,
    "cpu_count": os.cpu_count(),
    "load_avg_start": sys.argv[3],
    "load_avg_end": sys.argv[4],
    "phase3_workers": int(sys.argv[5]),
    "run_posthoc": os.environ.get("RUN_POSTHOC", "0") == "1",
    "start_epoch": int(sys.argv[6]),
    "end_epoch": int(sys.argv[7]),
    "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
}
def _hashes(path):
    d = {}
    for line in open(path):
        if line.strip():
            h, f = line.split(maxsplit=1)
            d[f.strip()] = h
    return d
before, after = _hashes(sys.argv[8]), _hashes(sys.argv[9])
files = sorted(set(before) & set(after))
ident = {f: before[f] == after[f] for f in files}
p13 = [f for f in files if not f.startswith("outputs/phase2/")]
out["identity"] = {
    "n_files": len(p13),
    "n_identical": sum(ident[f] for f in p13),
    "phase1_phase3_files": {f: ident[f] for f in p13},
    "phase2_files": {f: ident[f] for f in files if f.startswith("outputs/phase2/")},
    "note": "Phase 2 NUTS numbers vary with XLA CPU thread scheduling; MAP, Laplace and recovery numbers are deterministic.",
}
open(sys.argv[2], "w").write(json.dumps(out, indent=2) + "\n")
print("timing ->", sys.argv[2], out["total_seconds"], "s")
EOF
