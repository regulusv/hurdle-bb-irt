# Phase 5: Post-course causal 2x2 Harbor grid (turnkey, not run in the course)

> [!CAUTION]
> Personal compute only. Run these scripts on personal hardware or a personal cloud account with personal API keys. Never charge shared lab or institutional accounts. Nothing in this folder executed paid API calls during CS321M, and all course results spend $0.

## Goal

Phase 5 tests whether Stage-1 non-completion and Stage-2 dispersion separate under controlled interventions. Container resource headroom should shift Stage-1 completion, whereas sampling temperature should shift Stage-2 dispersion.

| Arm | Change | Fixed | Prediction (Gate 5B, across 6 models) |
| :--- | :--- | :--- | :--- |
| A (headroom) | 0.5x vs 2x container timeout and RAM | temperature 0.2 | Stage-1 intercepts shift, with `|Delta theta_m| <= 0.25` logit and Kendall tau >= 0.90. |
| B (entropy) | temperature 0.2 vs 1.0 | 2x headroom | Stage-2 `kappa` shifts, while Stage-1 completion stays inside its 95% CI. |

## Budget

| Step | Trials | Budget |
| :--- | ---: | ---: |
| Pilot burn check | 2 x 2 x 10 x 3 = 120 | at most $15 |
| Dense MCAR grid | 6 x 3 x 30 x 5 = 2,700 | about $120 |
| 2x2 intervention | 6 models across 3 conditions | about $80 API + $25 CPU |

## Steps

1. Pick the tasks. This step is offline and free.

   ```bash
   .venv/bin/python experiments/harbor_grid/select_30_tasks.py --n 30 --pilot 10
   ```

   The script stratifies tasks by Hurdle-BB-IRT difficulty quintile and by a high-non-completion flag. It writes `tasks_30.txt` and `tasks_pilot_10.txt`.

2. Fill in current list prices in `prices_usd_per_mtok.json`. The pilot stops when it cannot compute the cost of a trial.

3. Check the Harbor CLI flags with `harbor run --help`. If a flag name differs, override it with an environment variable, for example `FLAG_TASK=--task`.

4. Do a dry run. It prints the 40 `harbor run` commands and spends nothing.

   ```bash
   bash experiments/harbor_grid/run_pilot_120.sh
   ```

5. Do the paid pilot only on personal compute.

   ```bash
   EXECUTE=1 bash experiments/harbor_grid/run_pilot_120.sh
   ```

   After every (model, harness, task) job, the script reads the spend from each trial's `result.json`. It stops when total spend exceeds $15. It also stops when the mean cost per trial exceeds $0.05 after six trials (Gate 5A). If the mean is too high, drop the most expensive API or cut the grid from 30 to 24 tasks.

6. Convert the pilot logs with the Phase 1 parsers in `src/data/` (logging pre- and post-timeout verifier passes separately) and refit with `src/models/hurdle_bb_irt.py`.

## Files

| File | Purpose |
| :--- | :--- |
| `simulate_crossed_grid.py` | Pre-spend check, $0 on CPU (about 8 min per run on 24 workers): tests whether a crossed grid can recover standalone harness effects `eta_h`. Result in `outputs/phase5_presim/` and Appendix E: every tested design stays below `r = 0.92`, so the grid reports model-harness interactions `nu_mh` without ranking harnesses |
| `select_30_tasks.py` | Stratified task choice from Phase 1 and Phase 3 artifacts |
| `run_pilot_120.sh` | Pilot runner with hard cost caps. The default mode is a dry run. |
| `prices_usd_per_mtok.json` | Price table for the token-based cost fallback |
