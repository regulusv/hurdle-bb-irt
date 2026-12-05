# Crash or Capability? (`hurdle-bb-irt`)

> **One pass rate hides whether an AI agent failed the task, timed out, or just got lucky.**  
> Statistical modeling of **67,548** Terminal-Bench 2.0 trials (25 models × 18 harnesses) to predict 5-run reliability (`Pass^5`) for unseen model–harness pairs — **100% CPU, $0 API cost, 45s quickstart**.

### TL;DR — 4 Surprising Findings from 67k Agent Runs

- **13.4% of Harbor runs never finish (92% timeouts) — and timeouts cluster.**  
  Removing non-completions lifts mean `Pass^5` (`0.244 → 0.282`) without flipping leaderboard ranks. Treating timeouts as i.i.d. coin flips under-predicts 5-run completion (`57%` vs. `67%` observed); a Beta-Binomial hurdle fixes calibration (`ECE 0.102 → 0.010`).
- **Models aren't "consistent" — tasks and harnesses are.**  
  Across 42k repeated trials (95 pairs), per-model consistency adds **zero** holdout accuracy (`|ΔRMSE| ≤ 0.0003`). Predicting `Pass^5` beats recent IRT baselines and a hierarchical Binomial GLMM (`0.306` vs. `0.317` cold-start; `0.217` vs. `0.227` with 2 probes) via **task discrimination** and **Beta-Binomial task/harness dispersion**.
- **Simple beats fancy for RL prompt filtering.**  
  Picking tasks whose predicted `Pass@1` is closest to `50%` yields `51.4%` mixed GRPO groups (vs. `42.7%` for fixed `30–70%` filters) — matching the full dispersion wedge (`51.2%`) with zero extra complexity.
- **Small eval grids cannot rank harnesses.**  
  Model–harness interaction spread (`σ = 0.39`) outweighs standalone harness effects (`σ = 0.30`), so small crossed grids cannot reliably rank harnesses alone.


## Requirements

- Python 3.13 (tested with 3.13.15) on Linux or macOS.
- About 4 GB of free RAM for the quickstart and 1–3 GB per worker for the full run.

## Quickstart (under a minute on 8+ cores)

```bash
git clone https://github.com/regulusv/hurdle-bb-irt.git
cd hurdle-bb-irt
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m src.quickstart
```

On Debian or Ubuntu, `python3 -m venv` needs the `python3-venv` package. If the command fails with an `ensurepip` error, install that package first.

The quickstart does four things and never overwrites a shipped result:

1. It checks the data panel in `data/processed/` against `outputs/phase1/`.
2. It refits Hurdle-BB-IRT and the two IRT baselines on three leave-one-pair-out folds. Then it compares the new predictions with the shipped ones in `outputs/phase3/holdout_predictions.parquet`.
3. It recomputes the headline `Pass^5` and wedge RMSE table from the shipped predictions and compares it with `outputs/phase3/gate3a_holdout.json`.
4. With `--with-tests`, it also runs the full `pytest` suite (about 1.5 more minutes). Restore the inputs listed in [data/README.md](data/README.md) before using this option.

Expected output (about 32–47 s with 9 workers, ~140 s with `--with-tests` and 4 workers):

```text
quickstart: 10/10 checks passed in 47 s -> outputs/quickstart/quickstart_report.json
```

The command exits with code 1 if a check fails.

## Full reproduction (about 31 min on 24 workers)

The public checkout includes the processed tables and task definitions. The Harbor logs, trajectory metadata, and packed MATH outcomes are omitted. For the original inputs, restore these files locally from the project archive (see [data/README.md](data/README.md)). To fetch current inputs instead, add `REFRESH_RAW=1` to the command below. Updated upstream data can change the results.

```bash
SKIP_PAPER=1 REUSE_VENV=1 bash scripts/reproduce_all.sh
```

This runs the Phase 1–3 analyses and tests. Keep `SKIP_PAPER=1` because the public checkout omits the paper sources. To regenerate the omitted per-variant predictions in `outputs/phase3/posthoc_ablation_preds.parquet`, run the ablation command below. (Appendix E's pre-spend crossed-grid simulation runs separately via `.venv/bin/python experiments/harbor_grid/simulate_crossed_grid.py`.) Without `REUSE_VENV=1`, the script builds a fresh `.venv_repro/` from the pinned versions in `requirements.txt`. Other switches:

| Variable | Effect |
| :--- | :--- |
| `RUN_POSTHOC=1` | Run Stage 3P too: `posthoc_*.json`, the 8-variant ablation, and Appendix E's crossed-grid simulation (~1.5 h extra on 16–24 workers). |
| `SKIP_PAPER=1` | Skip the LaTeX build. |
| `WORKERS=N` | Number of holdout workers (default: half the cores, at most 24). |
| `REFRESH_RAW=1` | Download the raw logs again instead of using `data/raw/`. The public leaderboard keeps growing, so this can change the numbers. |

To run the post-hoc revision scripts on their own:

```bash
RUN_POSTHOC=1 SKIP_PAPER=1 REUSE_VENV=1 bash scripts/reproduce_all.sh              # full rebuild + post-hoc + Appendix E (~2 h)
.venv/bin/python -m src.eval.posthoc_revision --part all --workers 8  # post-hoc stats only: significance, RLVR, A/B, bounds (~10 min)
.venv/bin/python -m src.eval.run_ablation --workers 16 --n-draws 20   # post-hoc ablation (~65 min; --analyze-only reuses saved fits)
```

Every random step uses a fixed seed. Our logged clean-room rebuild (`outputs/repro_logs/idle_repro_timing.json`) took 1,847 s on 24 workers on a shared host starting at load average 57.5. That is 47 s over our frozen 1,800 s target, while a heavier shared-load run took 2,312 s. It produced byte-identical JSON for all ten Phase 1 and Phase 3 artifacts and identical holdout predictions. Only wall-clock timings, timestamps, PDF metadata, and Phase 2 NUTS thread-order Monte Carlo digits changed.

## Repository layout

| Path | Content |
| :--- | :--- |
| `src/data/` | Phase 1: Terminal-Bench 2.0 parsing, cost join, model–harness graph audit, Figure 1 |
| `src/models/` | Phase 2: Hurdle-BB-IRT, six baselines, NUTS cross-check, synthetic recovery gates |
| `src/eval/` | Phase 3: holdout splits, metrics, stratified bounds, runner, Figures 2–4 |
| `src/design/` | Phase 3: cost-aware A/B planner, rank fidelity, offline RLVR prompt selection |
| `src/quickstart.py` | Fast non-destructive reproduction check |
| `tests/` | Gate tests for Phases 1–3 |
| `data/raw/` | Task definitions and local input caches (see `data/README.md`) |
| `data/processed/` | Trial, cell, and task tables used by every model |
| `outputs/` | Every JSON artifact and figure quoted in the paper |
| `experiments/harbor_grid/` | Planned causal experiment and budget simulation (dry run by default, $0 in API charges) |

## Data sources and licenses

| Source | License |
| :--- | :--- |
| `harborframework/terminal-bench-2-leaderboard` (Hugging Face) | Apache-2.0 |
| `yoonholee/terminalbench-trajectories` (Hugging Face, metadata columns only) | Apache-2.0 |
| `laude-institute/terminal-bench-2` (GitHub, `task.toml` files) | Apache-2.0 |
| `ScalingIntelligence/monkey_business` (Hugging Face, MATH split) | MIT |

`data/README.md` gives the parsing rules, the column definitions, and how to rebuild `data/processed/` from `data/raw/`.

## Code license

MIT. See `LICENSE`.

## AI-use disclosure

The author used AI coding agents to write and test the code, to run the analyses, and to draft and revise this report. The author designed the study and set the evaluation gates in the written analysis plan before the Phase 1–3 runs. The author also checked every claim against the JSON artifacts. An independent agent audited data leakage, baselines, and every reported number.
