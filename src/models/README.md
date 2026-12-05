# `src/models`: Hurdle-BB-IRT, baselines, and MCMC checks (Phase 2)

## Files

| File | Content |
| :--- | :--- |
| `predictive.py` | Closed-form Pass^k, Pass@k, wedge, and rho_raw. Mixture laws for `s` and `P`. Probe updates. |
| `hurdle_bb_irt.py` | `HurdleBetaBinomialIRT`: MAP fit, Laplace-EM empirical Bayes, Laplace intervals. |
| `baselines.py` | Six baselines with the same `fit` / `predict` API. `BASELINES` maps name to class. |
| `mcmc_check.py` | NumPyro NUTS on the same joint density. `numpyro_check.py` is an alias. |
| `synthetic.py` | Prior simulator. It can reuse the real Phase-1 2-core cells as a template. |
| `run_phase2.py` | Gate runner. It writes `outputs/phase2/phase2_synthetic_summary.json`. |

## Model

Stage 1 uses all cells: `K_clean ~ Binomial(K_total, s)`, with `logit s = c_s + alpha_m + beta_h + gamma_i + u_mh`.

Stage 2 uses cells with `K_clean >= 1`: `S_sem ~ BetaBinomial(K_clean, mu phi, (1 - mu) phi)`, with `phi = (1 - rho) / rho`.

- `logit mu = a_i (theta_m + eta_h + nu_mh - b_i)`, with `a_i = exp(atilde_i)`.
- `logit rho = rho_0 + kappa_m + zeta_h + delta_i`.

Every main effect group sums to zero through an orthonormal contrast basis. The intercepts `c_s`, `b_0`, and `rho_0` hold the global levels. Group scales come from Laplace-EM empirical Bayes: `sigma_g^2 = (||x_g||^2 + tr Sigma_gg) / n_g`.

The Beta-Binomial log-pmf uses `lgamma` in float64. It uses `log(mu phi) = logsigmoid(eta_mu) - eta_rho`. The code applies no epsilon clamp.

## Predictors

- `predict(query, k, probe=None, mode="fresh" | "total")` returns `pass_pow_k_{raw,sem}`, `pass_at_k_{raw,sem}`, `wedge_{raw,sem}`, `p1_{raw,sem}`, `s_mean`, `mu_mean`, `rho_sem`, `rho_raw`, and `pair_seen`.
- For a cold-start pair, `u_mh` and `nu_mh` are integrated by Gauss-Hermite quadrature. Set `integrate_pair_effect=False` to get the plug-in single-Beta formula.
- A probe updates every Beta component to `(alpha + s0, beta + K0_clean - s0)`. It also re-weights the quadrature nodes, which gives the exact posterior over the pair effect.
- `mode="total"` counts the probe runs inside the `k` runs. `mode="fresh"` predicts `k` new runs.
- The raw Pass@k uses `1 - sP = (1 - s) + s (1 - P)`. All terms of that sum are positive, so the result stays exact for large `k`. The alternating spec formula is in `raw_pass_at_k_alternating` and is tested against the stable form.
- `predict_interval` gives Laplace credible intervals. For cold-start pairs, it draws `u_mh` and `nu_mh` once per pair and draw.

## Baselines

All six baselines share `fit(cells)` and `predict(query, k, probe, mode)`. Use `target="raw"` (default) or `target="sem"`. The torch baselines use the same Laplace-EM empirical Bayes as Hurdle-BB-IRT. The class docstrings in `baselines.py` list the per-baseline choices.

## Gates

Run `.venv/bin/python -m src.models.run_phase2`, then run `.venv/bin/pytest tests/test_phase2_models.py`. The JSON file stores a hash of `src/models/*.py`. The tests fail if that hash is stale.

The primary Gate 2C / 2D design uses the real Phase-1 2-core: its pairs, tasks, and per-cell `K_total`. The generator scales stay at the defaults in `synthetic.simulate_panel`. The JSON also reports two other designs:

- `phase1_plasmode` uses the same template. Its scales are the EB estimates from the real TB2 fit.
- `iid_sparse` uses a random sparse graph.

At the real-data scales, the harness main effect `eta_h` is small relative to the pair interaction `nu_mh`. Its recovery is therefore weaker in the plasmode design. Read the JSON before you interpret `eta_h` on the real data.
