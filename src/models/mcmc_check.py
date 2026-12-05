"""Full-Bayes NUTS cross-check of the Hurdle-BB-IRT MAP / Laplace fit.

The NumPyro model below is the exact joint density used by
``HurdleBetaBinomialIRT`` (same contrast bases, priors and likelihoods), with
the group scales fixed at the empirical-Bayes values learned by the PyTorch
fit. Gate 2C compares MAP point estimates with NUTS posterior means
(``r >= 0.97``) and checks ``R_hat <= 1.02`` and bulk ``ESS >= 400``. Gate 2D
checks the coverage of 95% credible intervals for ``Pass^k``.

If ``numpyro`` is not importable, ``run_nuts`` raises ``ImportError``; the
Laplace sampler in ``HurdleBetaBinomialIRT.sample_posterior`` is the fallback.
"""

from __future__ import annotations

import os
import time

# Expose several CPU devices so NUTS chains can run in parallel. This must be
# set before JAX initializes its backend.
os.environ.setdefault(
    "XLA_FLAGS", "--xla_force_host_platform_device_count=4"
)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.models import predictive as pred  # noqa: E402

try:  # noqa: SIM105
  import jax  # noqa: E402
  import jax.numpy as jnp  # noqa: E402
  from jax.scipy.special import betaln, gammaln  # noqa: E402
  import numpyro  # noqa: E402
  import numpyro.distributions as dist  # noqa: E402
  from numpyro.diagnostics import summary as np_summary  # noqa: E402
  from numpyro.infer import MCMC, NUTS  # noqa: E402

  jax.config.update("jax_enable_x64", True)
  HAVE_NUMPYRO = True
except ImportError:  # pragma: no cover
  HAVE_NUMPYRO = False

__all__ = ["HAVE_NUMPYRO", "run_nuts", "compare_map_nuts", "nuts_interval_coverage"]


def _log_sigmoid(x):
  return -jnp.logaddexp(0.0, -x)


def _bb_logpmf(s, n, eta_mu, eta_rho):
  log_a = _log_sigmoid(eta_mu) - eta_rho
  log_b = _log_sigmoid(-eta_mu) - eta_rho
  a, b, ab = jnp.exp(log_a), jnp.exp(log_b), jnp.exp(-eta_rho)
  return (
      gammaln(n + 1.0) - gammaln(s + 1.0) - gammaln(n - s + 1.0)
      + gammaln(s + a) + gammaln(n - s + b) - gammaln(n + ab)
      - gammaln(a) - gammaln(b) + gammaln(ab)
  )


def _binom_logpmf(k, n, eta):
  return (
      gammaln(n + 1.0) - gammaln(k + 1.0) - gammaln(n - k + 1.0)
      + k * _log_sigmoid(eta) + (n - k) * _log_sigmoid(-eta)
  )


def _arrays(model):
  """Constant arrays shared by the NumPyro density and the predictors."""
  d1, d2 = model._d1, model._d2
  to = lambda t: np.asarray(t.detach().numpy())
  return dict(
      qm=to(model._qm), qh=to(model._qh), qi=to(model._qi),
      m1=to(d1.m), h1=to(d1.h), i1=to(d1.i), p1=to(d1.p),
      kt1=to(d1.k_total), kc1=to(d1.k_clean),
      m2=to(d2.m), h2=to(d2.h), i2=to(d2.i), p2=to(d2.p),
      kc2=to(d2.k_clean), s2=to(d2.s_sem),
  )


def _numpyro_model(arr, sig, isd, nm, nh, ni, npair):
  qm, qh, qi = (jnp.asarray(arr[k]) for k in ("qm", "qh", "qi"))
  nrm = lambda name, size, sd: numpyro.sample(
      name, dist.Normal(0.0, sd).expand([size]).to_event(1)
  )
  # Stage 1.
  c_s = numpyro.sample("c_s", dist.Normal(0.0, isd))
  alpha = qm @ nrm("alpha_f", nm - 1, sig["alpha"])
  beta = qh @ nrm("beta_f", nh - 1, sig["beta"])
  gamma = qi @ nrm("gamma_f", ni - 1, sig["gamma"])
  u = nrm("u", npair, sig["u"])
  eta_s = c_s + alpha[arr["m1"]] + beta[arr["h1"]] + gamma[arr["i1"]] + u[arr["p1"]]
  numpyro.factor("ll1", _binom_logpmf(arr["kc1"], arr["kt1"], eta_s).sum())
  # Stage 2.
  theta = qm @ nrm("theta_f", nm - 1, sig["theta"])
  eta = qh @ nrm("eta_f", nh - 1, sig["eta"])
  nu = nrm("nu", npair, sig["nu"])
  b0 = numpyro.sample("b0", dist.Normal(0.0, isd))
  b = b0 + qi @ nrm("btilde_f", ni - 1, sig["btilde"])
  a = jnp.exp(qi @ nrm("atilde_f", ni - 1, sig["atilde"]))
  rho0 = numpyro.sample("rho0", dist.Normal(0.0, isd))
  kappa = qm @ nrm("kappa_f", nm - 1, sig["kappa"])
  zeta = qh @ nrm("zeta_f", nh - 1, sig["zeta"])
  delta = qi @ nrm("delta_f", ni - 1, sig["delta"])
  m2, h2, i2, p2 = arr["m2"], arr["h2"], arr["i2"], arr["p2"]
  eta_mu = a[i2] * (theta[m2] + eta[h2] + nu[p2] - b[i2])
  eta_rho = rho0 + kappa[m2] + zeta[h2] + delta[i2]
  numpyro.factor("ll2", _bb_logpmf(arr["s2"], arr["kc2"], eta_mu, eta_rho).sum())
  numpyro.deterministic("theta", theta)
  numpyro.deterministic("eta", eta)
  numpyro.deterministic("b", b)
  numpyro.deterministic("a", a)
  numpyro.deterministic("kappa", kappa)
  numpyro.deterministic("zeta", zeta)
  numpyro.deterministic("alpha", alpha)
  numpyro.deterministic("beta", beta)
  numpyro.deterministic("gamma", gamma)
  numpyro.deterministic("delta", delta)
  numpyro.deterministic("rho0_det", rho0)


def _init_from_map(model):
  """Initialize every chain at the MAP (NUTS still adapts and mixes)."""
  b1 = {k: v.detach().numpy() for k, v in model.layout1.unpack(model.x1).items()}
  b2 = {k: v.detach().numpy() for k, v in model.layout2.unpack(model.x2).items()}
  return dict(
      c_s=b1["c_s"][0], alpha_f=b1["alpha"], beta_f=b1["beta"],
      gamma_f=b1["gamma"], u=b1["u"], theta_f=b2["theta"], eta_f=b2["eta"],
      nu=b2["nu"], b0=b2["b0"][0], btilde_f=b2["btilde"],
      atilde_f=b2["atilde"], rho0=b2["rho0"][0], kappa_f=b2["kappa"],
      zeta_f=b2["zeta"], delta_f=b2["delta"],
  )


def run_nuts(
    model,
    num_warmup: int = 800,
    num_samples: int = 800,
    num_chains: int = 4,
    seed: int = 0,
    dense_mass: bool = False,
    target_accept: float = 0.85,
    progress_bar: bool = False,
):
  """NUTS on the fitted model's data with its learned (fixed) group scales.

  Returns a dict with ``samples`` (chain-grouped arrays), ``diagnostics``
  (max ``R_hat`` and min bulk ``ESS`` over every latent site) and ``seconds``.
  """
  if not HAVE_NUMPYRO:
    raise ImportError("numpyro is not installed")
  arr = _arrays(model)
  sig = dict(model.sigma)
  isd = model.config.intercept_sd
  args = (arr, sig, isd, model.n_models, model.n_harnesses, model.n_tasks,
          model.n_pairs)
  kernel = NUTS(
      _numpyro_model, dense_mass=dense_mass, target_accept_prob=target_accept,
      init_strategy=numpyro.infer.init_to_value(values=_init_from_map(model)),
  )
  n_dev = jax.local_device_count()
  mcmc = MCMC(
      kernel, num_warmup=num_warmup, num_samples=num_samples,
      num_chains=num_chains,
      chain_method="parallel" if n_dev >= num_chains else "sequential",
      progress_bar=progress_bar,
  )
  t0 = time.time()
  mcmc.run(jax.random.PRNGKey(seed), *args)
  secs = time.time() - t0
  samples = mcmc.get_samples(group_by_chain=True)
  latent = {k: np.asarray(v) for k, v in samples.items()
            if k.endswith("_f") or k in ("c_s", "u", "nu", "b0", "rho0")}
  summ = np_summary(latent, group_by_chain=True)
  rhat = max(float(np.nanmax(np.atleast_1d(s["r_hat"]))) for s in summ.values())
  ess = min(float(np.nanmin(np.atleast_1d(s["n_eff"]))) for s in summ.values())
  extra = mcmc.get_extra_fields(group_by_chain=True)
  n_div = int(np.asarray(extra["diverging"]).sum()) if "diverging" in extra else -1
  return dict(
      samples={k: np.asarray(v) for k, v in samples.items()},
      diagnostics=dict(max_r_hat=rhat, min_ess_bulk=ess, n_divergent=n_div,
                       num_chains=num_chains, num_samples=num_samples,
                       num_warmup=num_warmup),
      seconds=secs,
  )


def _flat(x):
  """Merge chain and draw axes."""
  return x.reshape((-1,) + x.shape[2:])


def compare_map_nuts(model, nuts_out) -> dict[str, float]:
  """Pearson r between MAP estimates and NUTS posterior means per block."""
  eff = {k: v.detach().numpy() for k, v in model.effects().items()}
  s = nuts_out["samples"]
  res = {}
  for blk in ("theta", "eta", "b", "a", "kappa", "zeta", "alpha", "beta"):
    post = _flat(s[blk]).mean(0)
    res[blk] = float(np.corrcoef(post, eff[blk])[0, 1])
  for blk in ("gamma", "u", "nu", "delta"):
    post = _flat(s[blk]).mean(0)
    res[blk] = float(np.corrcoef(post, eff[blk])[0, 1])
  res["min_r"] = min(res.values())
  return res


def _cell_draw_metrics(model, s, query: pd.DataFrame, k: int, max_draws=1000,
                       seed=0, sample_pair_effects: bool = True):
  """Per-draw ``Pass^k`` (raw, sem) for query cells.

  Cold-start pairs: with ``sample_pair_effects`` each posterior draw also
  draws ``u_mh ~ N(0, sigma_u^2)`` and ``nu_mh ~ N(0, sigma_nu^2)`` once per
  pair (interval for the realized cell value). Otherwise the pair effects are
  integrated by Gauss-Hermite (interval for the pair-averaged value).
  """
  query = query.reset_index(drop=True)
  d = model._query_data(query)
  m, h, i, p = (np.asarray(t.numpy()) for t in (d.m, d.h, d.i, d.p))
  qm, qh = (np.asarray(t.numpy()) for t in (model._qm, model._qh))
  fl = {kk: _flat(v) for kk, v in s.items()}
  n_tot = fl["c_s"].shape[0]
  rng = np.random.default_rng(seed)
  idx = rng.choice(n_tot, size=min(max_draws, n_tot), replace=False)
  unseen = p < 0
  safe = np.maximum(p, 0)
  su, snu = model.sigma["u"], model.sigma["nu"]
  keys = list(zip(query.model_id.astype(str), query.harness_id.astype(str)))
  uniq = sorted({kk for kk, un in zip(keys, unseen) if un})
  pos = {kk: j for j, kk in enumerate(uniq)}
  key_idx = np.array([pos.get(kk, 0) for kk in keys])
  if sample_pair_effects:
    z, w = np.zeros(1), np.ones(1)
  else:
    z, w = pred.gauss_hermite_normal(model.config.gh_nodes)
  out_raw, out_sem = [], []
  for t in idx:
    alpha = qm @ fl["alpha_f"][t]
    beta = qh @ fl["beta_f"][t]
    eta_s = (fl["c_s"][t] + alpha[m] + beta[h] + fl["gamma"][t][i]
             + np.where(unseen, 0.0, fl["u"][t][safe]))
    theta, eta = fl["theta"][t], fl["eta"][t]
    b, a = fl["b"][t], fl["a"][t]
    lin = theta[m] + eta[h] - b[i] + np.where(unseen, 0.0, fl["nu"][t][safe])
    eta_rho = (fl["rho0"][t] + fl["kappa"][t][m] + fl["zeta"][t][h]
               + fl["delta"][t][i])
    if sample_pair_effects and uniq:
      zz = rng.standard_normal((2, len(uniq)))
      eta_s = eta_s + np.where(unseen, su * zz[0][key_idx], 0.0)
      lin = lin + np.where(unseen, snu * zz[1][key_idx], 0.0)
    zg = np.where(unseen[:, None], z[None, :], 0.0)
    wg = np.where(unseen[:, None], w[None, :],
                  np.where(np.arange(len(z)) == 0, 1.0, 0.0)[None, :])
    s_nodes = 1 / (1 + np.exp(-(eta_s[:, None] + su * zg)))
    eta_mu = a[i][:, None] * (lin[:, None] + snu * zg)
    la = -np.logaddexp(0, -eta_mu) - eta_rho[:, None]
    lb = -np.logaddexp(0, eta_mu) - eta_rho[:, None]
    pk = pred.beta_pass_pow_k(np.exp(la), np.exp(lb), k)
    out_sem.append((wg * pk).sum(1))
    # u and nu are independent, so E[s^k P^k] = E[s^k] E[P^k] per cell.
    out_raw.append((wg * s_nodes**k).sum(1) * (wg * pk).sum(1))
  return np.stack(out_raw), np.stack(out_sem)


def nuts_interval_coverage(model, nuts_out, query: pd.DataFrame, truth: dict,
                           k: int = 5, level: float = 0.95) -> dict[str, float]:
  """Coverage of equal-tailed NUTS credible intervals for true ``Pass^k``.

  ``truth`` maps ``"raw"`` / ``"sem"`` to arrays of true cell values.
  """
  raw, sem = _cell_draw_metrics(model, nuts_out["samples"], query, k)
  lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
  res = {}
  for name, arr in (("raw", raw), ("sem", sem)):
    lo, hi = np.quantile(arr, lo_q, 0), np.quantile(arr, hi_q, 0)
    t = np.asarray(truth[name])
    res[f"coverage_{name}"] = float(np.mean((t >= lo) & (t <= hi)))
    res[f"mean_width_{name}"] = float(np.mean(hi - lo))
    res[f"post_mean_{name}"] = arr.mean(0)
  return res
