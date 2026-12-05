# Hurdle-BB-IRT

Code and data for the Stanford CS321M (AI Measurement Science) final project:

> **Crash or Capability? Hurdle Beta-Binomial IRT for Repeated-Trial Agent Evaluation.** Gilbert Gao, 2026.

A single pass rate mixes trial non-completions (exceptions such as timeouts that fail post-timeout verification), Stage-2 solve capability, and within-cell rollout dispersion. Hurdle-BB-IRT models them in two stages. Stage 1 fits a completion hurdle (Binomial in our frozen Phase 1–3 analysis plan, extended post hoc to Beta-Binomial). Stage 2 fits a Beta-Binomial 2PL item response model with dispersion terms across models, harnesses, and tasks. Post-hoc ablations show that at cold start (`K_0=0`), task discrimination `a_i` drives most of the gain over a Binomial GLMM. The Beta-Binomial law alone adds only the cold-start wedge gain. Once probe trials exist (`K_0=2`), the Beta-Binomial law alone beats the GLMM on all four metrics. Harness and task dispersion add a further gain, while per-model dispersion `kappa_m` adds none. A Beta-Binomial Stage 1 preserves the diagnostic hurdle split with no significant RMSE loss.

All results use public Terminal-Bench 2.0 trial logs and the `monkey_business` MATH samples. The Terminal-Bench funnel spans 68,438 parsed trials, 67,548 primary-run trials, and 42,353 2-core trials across 25 models, 18 harnesses, and 95 pairs. Everything runs on CPU and spends $0 on APIs.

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
| `experiments/harbor_grid/` | Post-course causal experiment and pre-spend simulation (dry run by default, $0 spent in the course) |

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
