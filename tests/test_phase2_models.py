"""Phase 2 tests: Hurdle-BB-IRT algebra, boundaries, recovery, MCMC, baselines.

Run from the project root::

    .venv/bin/pytest tests/test_phase2_models.py -q

Fast tests recompute Gates 2A / 2B and a one-seed Gate 2C recovery live. The
NUTS gates (2C MAP-vs-NUTS, 2D coverage) are expensive; they are checked from
``outputs/phase2/phase2_synthetic_summary.json`` written by
``python -m src.models.run_phase2``, and the file must carry the hash of the
current ``src/models`` code. Set ``PHASE2_LIVE_NUTS=1`` to also rerun a short
NUTS chain inside pytest.
"""

from __future__ import annotations

import json
import math
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
  sys.path.insert(0, ROOT)

from src.models import mcmc_check as mc  # noqa: E402  (sets XLA_FLAGS first)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from scipy import integrate, stats  # noqa: E402
import torch  # noqa: E402

from src.models import predictive as pred  # noqa: E402
from src.models import run_phase2  # noqa: E402
from src.models.baselines import BASELINES  # noqa: E402
from src.models.hurdle_bb_irt import (  # noqa: E402
    HurdleBetaBinomialIRT,
    HurdleConfig,
    beta_binomial_logpmf,
    theoretical_raw_pass_pow_k,
    theoretical_rho_raw,
)
from src.models.synthetic import simulate_panel  # noqa: E402

SUMMARY = os.path.join(ROOT, "outputs", "phase2", "phase2_synthetic_summary.json")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def small_panel():
  return simulate_panel(seed=3, n_models=8, n_harnesses=7, n_pairs=20,
                        n_tasks=40, n_heldout_pairs=4)


@pytest.fixture(scope="module")
def small_fit(small_panel):
  return HurdleBetaBinomialIRT(HurdleConfig(eb_iters=6)).fit(small_panel.cells)


@pytest.fixture(scope="module")
def summary():
  if not os.path.exists(SUMMARY):
    pytest.fail(f"Missing {SUMMARY}; run `python -m src.models.run_phase2`.")
  with open(SUMMARY) as f:
    return json.load(f)


# ---------------------------------------------------------------------------
# Gate 2A: Monte Carlo algebra
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cfg", run_phase2.GATE_2A_CONFIGS)
def test_gate_2a_monte_carlo(cfg):
  res = run_phase2.mc_check_config(*cfg, n_draws=1_000_000, seed=11)
  for key, err in res["abs_err"].items():
    assert err < 2e-3, (key, res)
  assert res["alternating_abs_err_vs_mc"] < 2e-3
  assert res["alternating_vs_stable_abs_diff"] < 1e-10


def test_gate_2a_rho_raw_heterogeneous_tasks():
  """Constant-s formula holds per stratum; pooling over tasks adds Var_i(s_i mu_i)."""
  res = run_phase2.mc_check_pooled(n_draws=1_000_000, seed=5)
  assert res["abs_err"] < 2e-3, res
  assert res["pooled_between"] > 0
  assert res["excess_over_constant_s"] > 0.01, res
  # Pooled formula reduces to the constant-s formula with one stratum.
  one = pred.theoretical_rho_raw_pooled([0.3], [0.4], [0.9])
  assert one["rho_raw"] == pytest.approx(float(theoretical_rho_raw(0.3, 0.4, 0.9)))
  assert one["between"] == pytest.approx(0.0, abs=1e-15)


def test_closed_forms_match_spec_formulas():
  mu, rho, s = 0.4, 0.25, 0.9
  phi = (1 - rho) / rho
  a, b = mu * phi, (1 - mu) * phi
  for k in range(1, 12):
    pk = [float(pred.beta_pass_pow_k(a, b, j)) for j in range(k + 1)]
    # Pass^k_raw = s^k Pass^k_sem.
    mix_s = pred.point_mixture([s])
    mix_p = pred.beta_mixture([a], [b])
    met = pred.compose_metrics(mix_s, mix_p, k)
    assert met["pass_pow_k_raw"][0] == pytest.approx(
        theoretical_raw_pass_pow_k(pk[k], s, k), rel=1e-12)
    # Pass@k_raw = 1 - sum_j C(k,j) (-s)^j Pass^j_sem.
    assert met["pass_at_k_raw"][0] == pytest.approx(
        pred.raw_pass_at_k_alternating(pk, s, k), abs=1e-10)
    # Semantic Pass@k via quadrature.
    q = integrate.quad(lambda p: (1 - (1 - p) ** k) * stats.beta.pdf(p, a, b), 0, 1)[0]
    assert met["pass_at_k_sem"][0] == pytest.approx(q, abs=1e-8)
  # rho_raw formula with s = 1 reduces to rho_sem.
  assert theoretical_rho_raw(rho, mu, 1.0) == pytest.approx(rho)


def test_stable_expansion_large_k():
  """The positive expansion stays accurate where the alternating one fails."""
  mu, rho, s, k = 0.3, 0.2, 0.9, 64
  phi = (1 - rho) / rho
  a, b = mu * phi, (1 - mu) * phi
  stable = pred.compose_metrics(pred.point_mixture([s]),
                                pred.beta_mixture([a], [b]), k)["pass_at_k_raw"][0]
  q = integrate.quad(lambda p: (1 - (1 - s * p) ** k) * stats.beta.pdf(p, a, b),
                     0, 1, limit=200)[0]
  assert stable == pytest.approx(q, abs=1e-9)


def test_beta_binomial_logpmf_matches_scipy():
  rng = np.random.default_rng(0)
  n = rng.integers(1, 9, 200).astype(float)
  s = np.floor(rng.random(200) * (n + 1))
  eta_mu = rng.normal(0, 2, 200)
  eta_rho = rng.normal(0, 1.5, 200)
  mu = 1 / (1 + np.exp(-eta_mu))
  rho = 1 / (1 + np.exp(-eta_rho))
  phi = (1 - rho) / rho
  ref = stats.betabinom.logpmf(s, n, mu * phi, (1 - mu) * phi)
  got = beta_binomial_logpmf(*(torch.tensor(x) for x in (s, n, eta_mu, eta_rho)))
  np.testing.assert_allclose(got.numpy(), ref, rtol=1e-9, atol=1e-9)


# ---------------------------------------------------------------------------
# Gate 2B: boundaries
# ---------------------------------------------------------------------------


def test_gate_2b_boundary_stability():
  res = run_phase2.gate_2b()
  assert res["grid_nan_or_inf_logpmf"] == 0
  assert res["grid_nan_or_inf_grad"] == 0
  assert res["n_nan_params"] == 0
  assert res["n_nan_predictions"] == 0
  assert res["total_nan"] == 0
  assert res["panel_frac_boundary_cells"] > 0.5
  # Fully separated models stay finite and ordered.
  sep = res["theta_separated_models"]
  assert math.isfinite(sep["all_one"]) and math.isfinite(sep["all_zero"])
  assert sep["all_one"] > sep["all_zero"]


def test_no_epsilon_clamp_in_likelihood_source():
  src = open(os.path.join(ROOT, "src", "models", "hurdle_bb_irt.py")).read()
  body = src.split("def beta_binomial_logpmf")[1].split("def binomial_logpmf_logit")[0]
  assert "clamp" not in body and "clip" not in body and "eps" not in body


# ---------------------------------------------------------------------------
# Predictors: cold start, probe, fresh vs total
# ---------------------------------------------------------------------------


def test_probe_update_matches_conjugate_beta():
  a, b, s = 1.3, 2.2, 0.85
  k0c, s0, k = 3, 2, 5
  met = pred.compose_metrics(pred.point_mixture([s]), pred.beta_mixture([a], [b]),
                             k, probe_total=[4], probe_clean=[k0c],
                             probe_sem=[s0])
  a2, b2 = a + s0, b + k0c - s0
  assert met["pass_pow_k_sem"][0] == pytest.approx(
      float(pred.beta_pass_pow_k(a2, b2, k)), rel=1e-12)
  assert met["pass_pow_k_raw"][0] == pytest.approx(
      s**k * float(pred.beta_pass_pow_k(a2, b2, k)), rel=1e-12)


def test_total_mode_satisfies_chain_rule():
  """E[P^k] = E[P^k0] * Pass^k(total | k0 successes), and Pass@k likewise."""
  a, b, s, k, k0 = 0.9, 1.7, 0.92, 5, 2
  mix_s, mix_p = pred.point_mixture([s]), pred.beta_mixture([a], [b])
  prior = pred.compose_metrics(mix_s, mix_p, k)
  p_all = s**k0 * float(pred.beta_pass_pow_k(a, b, k0))
  tot = pred.compose_metrics(mix_s, mix_p, k, probe_total=[k0],
                             probe_clean=[k0], probe_sem=[k0], mode="total")
  assert prior["pass_pow_k_raw"][0] == pytest.approx(
      p_all * tot["pass_pow_k_raw"][0], rel=1e-10)
  # Pass@k: P(no success in k) = sum over probe outcomes with zero successes.
  fail_prior = 1 - prior["pass_at_k_raw"][0]
  fail = 0.0
  for kc in range(k0 + 1):  # probe: kc survivors, zero semantic successes
    pz = math.comb(k0, kc) * s**kc * (1 - s) ** (k0 - kc)
    pw = float(np.exp(pred._log_beta(a, b + kc) - pred._log_beta(a, b)))
    t = pred.compose_metrics(mix_s, mix_p, k, probe_total=[k0],
                             probe_clean=[kc], probe_sem=[0], mode="total")
    fail += pz * pw * (1 - t["pass_at_k_raw"][0])
  assert fail_prior == pytest.approx(fail, rel=1e-10)


def test_gauss_hermite_probe_posterior_matches_quadrature():
  """GH mixture update over nu equals brute-force posterior integration."""
  eta0, a_i, snu, phi = -0.3, 1.2, 0.6, 2.5
  z, w = pred.gauss_hermite_normal(40)
  mu = 1 / (1 + np.exp(-a_i * (eta0 + snu * z)))
  mix = pred.beta_mixture((mu * phi)[None], ((1 - mu) * phi)[None],
                          log_w=np.log(w)[None])
  k0, s0, k = 3, 1, 5
  met = pred.compose_metrics(pred.point_mixture([1.0]), mix, k,
                             probe_total=[k0], probe_clean=[k0], probe_sem=[s0])

  def integrand(v, power):
    m = 1 / (1 + np.exp(-a_i * (eta0 + snu * v)))
    al, be = m * phi, (1 - m) * phi
    lik = stats.betabinom.pmf(s0, k0, al, be)
    post_pk = float(pred.beta_pass_pow_k(al + s0, be + k0 - s0, power))
    return stats.norm.pdf(v) * lik * post_pk

  num = integrate.quad(integrand, -10, 10, args=(k,))[0]
  den = integrate.quad(integrand, -10, 10, args=(0,))[0]
  assert met["pass_pow_k_sem"][0] == pytest.approx(num / den, rel=1e-6)


def test_model_predictors_cold_and_probed(small_fit, small_panel):
  held = small_panel.params["heldout_cells"]
  out = small_fit.predict(held, 5)
  assert not out.pair_seen.any()
  for col in ("pass_pow_k_raw", "pass_at_k_raw", "pass_pow_k_sem",
              "pass_at_k_sem", "rho_raw"):
    assert out[col].between(0, 1).all()
  # Hurdle collapse: raw <= semantic for Pass^k, wedges non-negative.
  assert (out.pass_pow_k_raw <= out.pass_pow_k_sem + 1e-12).all()
  assert (out.wedge_raw >= -1e-12).all() and (out.wedge_sem >= -1e-12).all()
  row = held.iloc[0]
  cs = small_fit.predict_cold_start(row.model_id, row.harness_id, row.task_id, 5)
  assert cs["pass_pow_k_raw"] == pytest.approx(out.pass_pow_k_raw.iloc[0])
  plug = small_fit.predict_cold_start(row.model_id, row.harness_id, row.task_id,
                                      5, integrate_pair_effect=False)
  # Plug-in path equals the spec single-Beta formula.
  phi = (1 - plug["rho_sem"]) / plug["rho_sem"]
  a, b = plug["mu_mean"] * phi, (1 - plug["mu_mean"]) * phi
  assert plug["pass_pow_k_sem"] == pytest.approx(
      float(pred.beta_pass_pow_k(a, b, 5)), rel=1e-9)
  assert plug["pass_pow_k_raw"] == pytest.approx(
      plug["s_mean"] ** 5 * plug["pass_pow_k_sem"], rel=1e-9)
  good = small_fit.predict_probed(row.model_id, row.harness_id, row.task_id, 5,
                                  k0_total=2, k0_clean=2, s0_sem=2)
  bad = small_fit.predict_probed(row.model_id, row.harness_id, row.task_id, 5,
                                 k0_total=2, k0_clean=2, s0_sem=0)
  assert good["pass_pow_k_sem"] > cs["pass_pow_k_sem"] > bad["pass_pow_k_sem"]
  tot_bad = small_fit.predict_probed(row.model_id, row.harness_id, row.task_id,
                                     5, 2, 2, 0, mode="total")
  assert tot_bad["pass_pow_k_raw"] == 0.0
  tot_good = small_fit.predict_probed(row.model_id, row.harness_id, row.task_id,
                                      5, 2, 2, 1, mode="total")
  assert tot_good["pass_at_k_raw"] == 1.0


def test_prediction_uses_no_query_labels(small_fit, small_panel):
  """Cold-start output must not change when held-out labels are scrambled."""
  held = small_panel.params["heldout_cells"].copy()
  a = small_fit.predict(held, 5)
  held[["K_total", "K_clean", "S_sem", "S_raw"]] = 0
  held["true_mu"] = 0.0
  b = small_fit.predict(held, 5)
  pd.testing.assert_frame_equal(a, b)


def test_laplace_interval_contains_mean(small_fit, small_panel):
  ci = small_fit.predict_interval(small_panel.cells.head(50), 5, n_draws=100)
  for m in ("pass_pow_k_raw", "pass_pow_k_sem"):
    assert (ci[f"{m}_lo"] <= ci[f"{m}_mean"]).all()
    assert (ci[f"{m}_mean"] <= ci[f"{m}_hi"]).all()


# ---------------------------------------------------------------------------
# Gate 2C: recovery (live, one seed) and MAP vs NUTS (artifact)
# ---------------------------------------------------------------------------


def test_gate_2c_recovery_live(summary):
  """Refit the primary design, first seed, and reproduce the JSON numbers.

  The gate itself is the mean over seeds (``test_gate_2c_artifact``); this
  test makes sure those numbers come from the current code and data.
  """
  g = summary["gate_2c"]
  tpl = run_phase2.phase1_template()
  assert (tpl is not None) == (g["primary_design"] == "phase1_template")
  design = (run_phase2.design_kwargs("phase1_template", tpl)
            if tpl is not None else run_phase2.design_kwargs("iid_sparse"))
  seed = run_phase2.RECOVERY_SEEDS[0]
  _, _, r, _ = run_phase2.recovery_one(seed, design)
  ref = next(x for x in g["designs"][g["primary_design"]]["per_seed"]
             if x["seed"] == seed)["r"]
  for k in ("theta", "eta", "b", "kappa", "zeta"):
    assert r[k] == pytest.approx(ref[k], abs=1e-4), (k, r[k], ref[k])
  assert min(r["theta"], r["b"]) >= 0.92, r
  assert min(r["kappa"], r["zeta"]) >= 0.80, r


def test_summary_is_current(summary):
  assert summary["code_sha256_16"] == run_phase2._code_hash(), (
      "phase2_synthetic_summary.json is stale; rerun python -m src.models.run_phase2")
  assert not summary["quick"]


def test_gate_2a_2b_artifact(summary):
  assert summary["gate_2a"]["passed"] and summary["gate_2a"]["max_abs_err"] < 2e-3
  assert summary["gate_2b"]["passed"] and summary["gate_2b"]["total_nan"] == 0


def test_gate_2c_artifact(summary):
  """Gate 2C clauses that pass: theta, b, kappa, zeta, and MAP vs NUTS."""
  g = summary["gate_2c"]
  assert len(g["seeds"]) >= 10
  for k in ("theta", "b"):
    assert g["mean_r"][k] >= 0.92, (k, g["mean_r"])
  for k in ("kappa", "zeta"):
    assert g["mean_r"][k] >= 0.80, (k, g["mean_r"])
  for k in ("theta", "eta", "b", "kappa", "zeta"):
    assert g["map_vs_nuts_r"][k] >= 0.97, (k, g["map_vs_nuts_r"])
  assert g["nuts_diagnostics"]["max_r_hat"] <= 1.02
  assert g["nuts_diagnostics"]["min_ess_bulk"] >= 400
  assert g["map_vs_nuts_passed"]
  # The JSON must report the eta clause honestly.
  assert g["clause_passed"]["eta"] == (g["mean_r"]["eta"] >= 0.92)
  assert g["passed"] == all(g["clause_passed"].values()) and g["map_vs_nuts_passed"]


@pytest.mark.xfail(strict=True, reason=(
    "Pre-registered Gate 2C eta clause (mean r >= 0.92 over >= 10 seeds) "
    "fails: eta_h is weakly identified on the TB2 2-core (verifier #37)."))
def test_gate_2c_eta_clause(summary):
  assert summary["gate_2c"]["mean_r"]["eta"] >= 0.92


def test_gate_2d_artifact(summary):
  g = summary["gate_2d"]
  assert 0.92 <= g["nuts_coverage_raw"] <= 0.98
  assert 0.92 <= g["nuts_coverage_sem"] <= 0.98
  assert g["passed"]


def test_gate_2d_coldstart_replicated(summary):
  """Cold-start intervals stay calibrated over 4 x 30 held-out pairs."""
  st = summary["gate_2d"].get("coldstart_coverage_study")
  if st is None:
    pytest.skip("no Phase-1 template; cold-start study not run")
  prim = st["phase1_template"]
  for nm in ("raw", "sem"):
    assert 0.92 <= prim[f"mean_coldstart_coverage_{nm}"] <= 0.98, prim
    assert 0.92 <= prim[f"mean_observed_coverage_{nm}"] <= 0.98, prim
  # Plasmode (real-scale) coverage is reported as a caveat, not gated.
  assert "phase1_plasmode" in st


@pytest.mark.skipif(os.environ.get("PHASE2_LIVE_NUTS") != "1",
                    reason="set PHASE2_LIVE_NUTS=1 for a live NUTS rerun")
def test_live_nuts_short(small_fit):
  out = mc.run_nuts(small_fit, num_warmup=300, num_samples=300)
  cmp = mc.compare_map_nuts(small_fit, out)
  assert min(cmp[k] for k in ("theta", "eta", "b")) >= 0.97, cmp


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(BASELINES))
def test_baseline_api(name, small_panel):
  cells = small_panel.cells
  held = small_panel.params["heldout_cells"]
  model = BASELINES[name]().fit(cells)
  out = model.predict(held, 5)
  for col in ("pass_pow_k_raw", "pass_at_k_raw", "wedge_raw", "p1_raw"):
    assert out[col].notna().all() and out[col].between(-1e-12, 1 + 1e-12).all()
  assert out["pass_pow_k_sem"].isna().all()
  probe = pd.DataFrame(dict(K0_total=[2] * len(held), K0_clean=[2] * len(held),
                            S0_sem=[1] * len(held)))
  tot = model.predict(held, 5, probe=probe, mode="total")
  assert (tot.pass_at_k_raw == 1.0).all()
  assert (tot.pass_pow_k_raw == 0.0).all()
  sem = BASELINES[name](target="sem").fit(cells).predict(held, 5)
  assert sem["pass_pow_k_sem"].notna().all() and sem["pass_pow_k_raw"].isna().all()


def test_glmm_quadrature_matches_scipy():
  from src.models.baselines import HierarchicalBinomialGLMM
  tr = simulate_panel(seed=5, n_models=5, n_harnesses=4, n_pairs=10, n_tasks=20)
  g = HierarchicalBinomialGLMM().fit(tr.cells)
  q = tr.cells.head(3)
  mix = g._mixture(q)
  m, h, i, p = g._codes(q)
  lin = g._linear(g.layout.unpack(g.x), m, h, i, p).numpy()
  for j in range(3):
    ref = integrate.quad(lambda e: (1 / (1 + np.exp(-(lin[j] + e)))) ** 5
                         * stats.norm.pdf(e, 0, g.sigma_cell), -12, 12)[0]
    assert mix.moment(5)[j] == pytest.approx(ref, rel=1e-6)


def test_binarized_threshold_and_clamp():
  from src.models.baselines import BinarizedBackboneScaffoldIRT, ClampedBetaIRT
  assert BinarizedBackboneScaffoldIRT().threshold == 0.5
  assert ClampedBetaIRT().eps == 0.05


def test_hurdle_beats_bernoulli_baselines_on_synthetic_coldstart(summary):
  tab = summary["synthetic_coldstart_rmse"]
  h = tab["HurdleBetaBinomialIRT"]["rmse_pass_pow_5_raw"]
  for name in ("EmpiricalPassAt1PlugIn", "TwoPLIRT", "BinarizedBackboneScaffoldIRT"):
    assert h < tab[name]["rmse_pass_pow_5_raw"], (name, tab)
