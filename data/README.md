# Phase 1 data (`data/`)

To reproduce the original run, restore `data/raw/harbor/`, `data/raw/yoonholee/`, and `data/processed/monkey_business_bits.npz` locally from the project archive. Git ignores these paths. On a fresh public checkout, use `--refresh` to download current inputs and regenerate the packed outcomes. Upstream changes can affect the results.

Run one of the first two commands, then run the tests.

```bash
.venv/bin/python -m src.data.run_phase1            # uses cached raw files
.venv/bin/python -m src.data.run_phase1 --refresh  # re-downloads raw metadata (~5 min)
.venv/bin/pytest tests/test_phase1_data.py -q      # Gates 1A, 1B, 1C
```

All numbers live in `outputs/phase1/phase1_audit_summary.json`.

## Sources

| Source | What we read | Cache |
| :--- | :--- | :--- |
| `harborframework/terminal-bench-2-leaderboard` (HF) | `metadata.yaml`, job `config.json`, job `result.json` (`reward_stats`, `exception_stats`). Per-trial `result.json` only for 2 jobs without job-level stats. | `raw/harbor/` |
| `yoonholee/terminalbench-trajectories` (HF) | Metadata columns only (no `steps` traces), via `HfFileSystem` + pyarrow column projection. | `raw/yoonholee/` |
| `laude-institute/terminal-bench-2` @ `69671fb` | `task.toml` per task (agent timeout, difficulty). | `raw/tb2_tasks/` |
| `ScalingIntelligence/monkey_business` (HF) | `is_corrects` column of the MATH split, 13 models. | `processed/monkey_business_*` |

## Files in `processed/`

| File | Grain |
| :--- | :--- |
| `trials_tb2.parquet` | One row per trial (shared schema contract, plus extras below). |
| `cells_tb2.parquet` | One row per `(model_id, harness_id, task_id)` of the primary run of each pair. |
| `tasks_tb2.parquet` | One row per TB2 task: `agent_timeout_sec`, `verifier_timeout_sec`, `difficulty`, `category`. |
| `monkey_business_counts.parquet` | `(model_id, task_id, K_total, S_pass)`, MATH, 128 problems x 10,000 samples. |
| `monkey_business_bits.npz` | Packed per-sample correctness bits (exact subsampling). Key `task_ids` gives row order. |

## Rules

1. Trial universe of a Harbor job is `reward_stats` U `exception_stats`. The official mean equals `#(reward == 1) / |U|` for every job (Gate 1A). Failed attempts that Harbor retried have no trial directory and are not in the official `n_trials`. We drop them only when that exactly reconciles `|U|` with `n_trials` (1 job, 36 attempts).
2. `Z_survive = 0` iff the trial is in `exception_stats` and its reward is not 1.0. A trial with an exception and reward 1.0 (for example an agent timeout after the task already passed) keeps `Z = 1`, `Y = 1`. This reproduces the official mean and keeps `Z = 0 => Y = 0`. The exception is kept in `exc_type_any` and `benign_exception = True`.
3. `exc_is_exogenous` is True for sandbox / environment-start / Daytona / provider-API / agent-setup errors (and inferred missing slots). It is False for `AgentTimeoutError`, context limits, verifier errors, non-zero agent exit and unspecified harness crashes (`RuntimeError` and similar). `exc_category` gives the coarse class.
4. Task ids: `trial_name.rsplit("__", 1)[0]`, with one alias (`install-windows-3-11` -> `install-windows-3.11`, newer registry spelling of the same task).
5. Model ids are merged only across spellings of the same model (case, `-` vs `.`, provider prefix, `@provider`, snapshot date, `:cloud`). For Harbor the folder model wins over `metadata.yaml` (one metadata file names the wrong Gemini version) and over config codenames (`aurora-01-21`, `opus`). Submissions that list several models get `model_id = "multi:<a>+<b>..."` and stay out of the graph. See `outputs/phase1/alias_table.csv`.
6. Harness ids merge only identical agents. Evidence: the same folder agent name, the same import class (`WOZCODE` / `WozCode`), or yoonholee trial names that coincide with a Harbor submission. Examples: `ruley` = CodeBrain-1, `sage` = OpenSage, `terminus-3-3` = Terminus-KIRA, `final` = MAYA, `claude-code-enhanced` = Crux. CodeBrain-1 and CodeBrain-1.5 stay distinct.
7. Yoonholee-only `(agent, model)` pairs (no trial-name overlap with Harbor) add the pre-Harbor leaderboard runs. They have no exception labels, so `z_source = "yoonholee_inferred"`:
   - A trial with `duration_seconds >= factor x agent_timeout_sec` gets `AgentTimeoutError`. The factor maximizes Z accuracy against the true Harbor labels on the overlap (see `yoonholee_join.timeout_rule` in the summary).
   - Each missing slot in a `(pair, task)` cell with fewer than 5 rows becomes a `Z = 0` row with `exc_type = "MissingTrialInferred"` (exogenous) and `trial_name = <task>__MISSING<j>`.
   - 11 pairs list every trial twice (one copy without `trial_id`). We keep one row per `(agent, model, trial_name)`.
8. One primary run per `(model_id, harness_id)`: Harbor over yoonholee, then median K >= 5, then more trials, then latest start. Non-primary rows remain with `is_primary_run = False` and `in_2core = False`. `cells_tb2` uses primary runs only.
9. Graph: bipartite graph over primary single-model pairs with median `K_total >= 5`. `in_2core` = edge of the largest connected component of the 2-core. `is_non_bridge_2core` = `in_2core` and not a bridge of that component.
10. `trial_idx`: order within `(submission_id, task_id)` by `(job, started_at, trial_name)`.
11. `started_at`: ISO-8601 UTC string, or missing (`None`, never `""`). `started_at_source` records the fallback step. The chain is `trial_result` (Harbor per-trial file) -> `yoonholee_trial` -> `yoonholee_ended` -> `job_result` -> `job_folder` (`YYYY-MM-DD__HH-MM-SS` folder name) -> `pair_median` (same submission) -> `missing`. We read naive Harbor timestamps as UTC. 11 yoonholee-only terminus-2 pairs have no timestamp at all.
12. Phase-1 statistics (`graph_audit.py`): per-cell Pass^5 uses the Jeffreys posterior mean E[p^5] on both the raw and the clean side. Rank flips use the strict intersection-union paired task bootstrap. The plan's original Gate-1C flip / rho clause fails and is kept as a strict `xfail` test. The revised Gate 1C (a documented plan revision) tests P(Z=0) >= 10%, the raw-vs-clean Pass^5 gap, and within-agent task clustering of aborts.
13. Cost: `cost_cents_logged` = Harbor per-trial `cost_usd x 100` or yoonholee `cost_cents` (a yoonholee `0.0` with no token counts is treated as missing). `cost_usd` falls back to tokens x list price, then task-median tokens x the model's list price, then pair / model / global median. `cost_source` records the rule and `cost_is_imputed = cost_source != "logged"`.

## Extra columns in `trials_tb2.parquet`

`job`, `source` (`harbor` / `yoonholee`), `z_source`, `is_primary_run`, `is_multi_model`, `exc_type_any`, `exc_category`, `benign_exception`, `reward` (raw reward, NaN when the verifier never ran), `cost_source`, `model_id_rule`, `started_at_source`.

Extra columns in `cells_tb2.parquet`: `n_exogenous_aborts`, `submission_id`, `source`, `z_source`, `is_multi_model`, `frac_cost_imputed`, `started_at_source`.
