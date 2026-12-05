"""Six baselines with one fit / predict API (Phase 2 / Phase 3 comparisons).

Every baseline follows the same contract as ``HurdleBetaBinomialIRT``:

* ``fit(cells)``: ``cells`` has ``model_id, harness_id, task_id, K_total,
  K_clean, S_sem`` (``S_raw == S_sem``).
* ``predict(query, k, probe=None, mode="fresh")`` returns ``pass_pow_k_*``,
  ``pass_at_k_*``, ``wedge_*``, ``p1_*`` and ``mu_mean`` columns.

``target="raw"`` (default) fits raw outcomes ``S_raw / K_total`` and fills the
``*_raw`` columns. ``target="sem"`` fits ``S_sem / K_clean`` on cells with
``K_clean >= 1`` and fills the ``*_sem`` columns. The other family is ``NaN``:
no baseline has a Stage-1 hurdle.

Probes (``K0_total, K0_clean, S0_sem`` per query row) update each baseline in
its own family: Beta-based models update conjugately, Gauss-Hermite mixtures
re-weight their nodes (exact posterior over the cell effect), and Bernoulli
point-mass (Bernoulli) models treat runs as independent, so by default a probe
does not move ``p`` (``probe_pseudocount=None``; with ``mode="total"`` the probe
outcomes are still counted). Setting ``probe_pseudocount=n0`` instead applies
the plug-in shrinkage ``p <- (s0 + n0 p) / (k0 + n0)``. Use the default when
the model was refit on train + probe cells (the Phase-3 K0=2 protocol), since
the probe then already informs the fit.

Baselines:
  1. ``EmpiricalPassAt1PlugIn``: leaderboard plug-in. Per-pair pooled Bernoulli
     rate; unseen pairs use a logit-additive model + harness combination.
  2. ``TwoPLIRT``: ``torch_measure``-style 2PL on binomial trial counts with
     agent ability ``theta_m + eta_h + nu_mh``; iid Bernoulli extrapolation.
  3. ``BinarizedBackboneScaffoldIRT`` (arXiv:2604.00594): binarize each cell at
     pass rate >= 0.5, additive 2PL ``a_i (theta_m + eta_h - b_i)``, Bernoulli
     extrapolation of the predicted probability.
  4. ``ClampedBetaIRT`` (arXiv:2606.07616): Beta regression on clamped
     ``p_hat in [eps, 1 - eps]`` (``eps = 0.05``), additive 2PL mean, one global
     precision. Pass^k / Pass@k use the fitted Beta moments.
  5. ``HierarchicalBinomialGLMM`` (HiBayES, arXiv:2505.05602): single-stage
     ``Binomial(K_total, p)`` with ``logit p = c + theta_m + eta_h + nu_mh +
     b_i + eps_cell``, ``eps_cell ~ N(0, sigma_cell^2)`` integrated by
     Gauss-Hermite quadrature in the likelihood and in the predictor.
  6. ``SingleHarnessBetaBinomial`` (arXiv:2510.05197): per-agent ``(m, h)``
     pooled Beta-Binomial over tasks; no cross-harness sharing, no hurdle.
     Unseen pairs fall back to the model-pooled Beta, then the global Beta.

Torch baselines 2-5 share ``map_eb_fit``: MAP with Gaussian group priors whose
scales are set by the same Laplace-EM empirical Bayes used by Hurdle-BB-IRT, so
no model gets a tuning advantage.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Callable

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from src.models import predictive as pred
from src.models.hurdle_bb_irt import (
    _Block,
    _Layout,
    _validate,
    beta_binomial_logpmf,
    binomial_logpmf_logit,
    contrast_basis,
)

__all__ = [
    "BaselineModel",
    "EmpiricalPassAt1PlugIn",
    "TwoPLIRT",
    "BinarizedBackboneScaffoldIRT",
    "ClampedBetaIRT",
    "HierarchicalBinomialGLMM",
    "SingleHarnessBetaBinomial",
    "ALL_BASELINES",
    "BASELINES",
    "FAST_KWARGS",
    "map_eb_fit",
]

torch.set_default_dtype(torch.float64)


# ---------------------------------------------------------------------------
# Shared MAP + Laplace-EM fitter
# ---------------------------------------------------------------------------


def _lbfgs(f, x0, max_iter=500, rounds=4):
  x = x0.clone().requires_grad_(True)
  opt = torch.optim.LBFGS(
      [x], lr=1.0, max_iter=max_iter, tolerance_grad=1e-10,
      tolerance_change=1e-14, history_size=50, line_search_fn="strong_wolfe",
  )

  def closure():
    opt.zero_grad()
    loss = f(x)
    loss.backward()
    return loss

  for _ in range(rounds):
    opt.step(closure)
  return x.detach()


def map_eb_fit(
    neg_log_lik: Callable[[dict], torch.Tensor],
    layout: _Layout,
    sigma_init: dict[str, float],
    x0: torch.Tensor | None = None,
    intercept_sd: float = 5.0,
    empirical_bayes: bool = True,
    eb_iters: int = 30,
    eb_tol: float = 2e-3,
    sigma_bounds=(0.03, 5.0),
    hessian: bool = True,
):
  """MAP under ``N(0, sigma_g^2)`` block priors with Laplace-EM group scales.

  Blocks whose ``group`` is ``None`` get ``N(0, intercept_sd^2)``; blocks whose
  group is ``"free"`` get no prior (for example a log-precision).
  """
  sigma = dict(sigma_init)
  x = torch.zeros(layout.size) if x0 is None else x0.clone()

  def make_f(sig):
    def f(v):
      blk = layout.unpack(v)
      tot = neg_log_lik(blk)
      for name, b in layout.blocks.items():
        if b.group == "free":
          continue
        sd = intercept_sd if b.group is None else sig[b.group]
        tot = tot + 0.5 * (blk[name] ** 2).sum() / sd**2
      return tot
    return f

  cov = None
  n_iter = eb_iters if empirical_bayes else 1
  for _ in range(n_iter):
    f = make_f(dict(sigma))
    x = _lbfgs(f, x)
    if not (empirical_bayes or hessian):
      break
    hmat = torch.func.hessian(f)(x)
    cov = torch.linalg.inv(0.5 * (hmat + hmat.T))
    if not empirical_bayes:
      break
    new = dict(sigma)
    for name, b in layout.blocks.items():
      if b.group in (None, "free") or b.size == 0:
        continue
      sl = layout.slice(name)
      ss = float((x[sl] ** 2).sum() + torch.diagonal(cov)[sl].sum())
      new[b.group] = float(np.clip(math.sqrt(ss / b.size), *sigma_bounds))
    rel = max(abs(new[g] - sigma[g]) / sigma[g] for g in new)
    sigma = new
    if rel < eb_tol:
      f = make_f(dict(sigma))
      x = _lbfgs(f, x)
      break
  return x, cov, sigma


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------


class BaselineModel:
  """Common indexing, target selection and metric composition."""

  name = "baseline"
  #: Whether the per-cell latent law is a point mass (probe heuristic applies).
  point_mass = False

  def __init__(self, target: str = "raw", probe_pseudocount: float | None = None,
               eb_iters: int = 30, eb_tol: float = 2e-3):
    if target not in ("raw", "sem"):
      raise ValueError("target must be 'raw' or 'sem'")
    self.target = target
    self.probe_pseudocount = probe_pseudocount
    self.eb_kw = dict(eb_iters=eb_iters, eb_tol=eb_tol)

  # Data handling -----------------------------------------------------------
  def _counts(self, cells: pd.DataFrame):
    if self.target == "raw":
      n = cells["K_total"].to_numpy(dtype=np.float64)
      y = cells["S_sem"].to_numpy(dtype=np.float64)
      keep = n >= 1
    else:
      n = cells["K_clean"].to_numpy(dtype=np.float64)
      y = cells["S_sem"].to_numpy(dtype=np.float64)
      keep = n >= 1
    return cells.loc[keep].reset_index(drop=True), n[keep], y[keep]

  def _index(self, cells: pd.DataFrame):
    self.model_ids = sorted(cells["model_id"].astype(str).unique())
    self.harness_ids = sorted(cells["harness_id"].astype(str).unique())
    self.task_ids = sorted(cells["task_id"].astype(str).unique())
    self.pair_ids = sorted(
        set(zip(cells["model_id"].astype(str), cells["harness_id"].astype(str)))
    )
    self._m = {k: j for j, k in enumerate(self.model_ids)}
    self._h = {k: j for j, k in enumerate(self.harness_ids)}
    self._i = {k: j for j, k in enumerate(self.task_ids)}
    self._p = {k: j for j, k in enumerate(self.pair_ids)}

  def _codes(self, df: pd.DataFrame, strict: bool = True):
    def look(col, idx):
      vals = [idx.get(str(x), -1) for x in df[col]]
      if strict and min(vals, default=0) < 0:
        raise KeyError(f"{self.name}: unseen {col} in query.")
      return torch.tensor(vals)

    m = look("model_id", self._m)
    h = look("harness_id", self._h)
    i = look("task_id", self._i)
    p = torch.tensor([
        self._p.get((str(a), str(b)), -1)
        for a, b in zip(df["model_id"], df["harness_id"])
    ])
    return m, h, i, p

  # Interface ---------------------------------------------------------------
  def fit(self, cells: pd.DataFrame) -> "BaselineModel":
    raise NotImplementedError

  def _mixture(self, query: pd.DataFrame) -> pred.Mixture:
    """Per-cell law of the per-trial success probability in the target family."""
    raise NotImplementedError

  def predict(
      self, query: pd.DataFrame, k: int, probe: pd.DataFrame | None = None,
      mode: str = "fresh",
  ) -> pd.DataFrame:
    query = query.reset_index(drop=True)
    mix = self._mixture(query)
    n = mix.n
    if probe is not None:
      probe = probe.reset_index(drop=True)
      s0 = probe["S0_sem"].to_numpy()
      k0 = probe["K0_total" if self.target == "raw" else "K0_clean"].to_numpy()
    else:
      s0 = np.zeros(n, dtype=np.int64)
      k0 = np.zeros(n, dtype=np.int64)
    if self.point_mass and probe is not None and self.probe_pseudocount:
      # Plug-in shrinkage of a point estimate toward the probe rate.
      p_hat = mix.mean()
      n0 = self.probe_pseudocount
      p_post = (s0 + n0 * p_hat) / (k0 + n0)
      mix = pred.point_mixture(p_post)
      if mode == "total":
        # Keep probe outcome bookkeeping, but do not update the point twice.
        met = self._compose_total_point(mix, k, k0, s0)
      elif mode == "fresh":
        met = pred.compose_metrics(pred.point_mixture(np.ones(n)), mix, k)
      else:
        raise ValueError(f"Unknown mode {mode!r}")
    else:
      ones = pred.point_mixture(np.ones(n))
      met = pred.compose_metrics(
          ones, mix, k, probe_total=k0, probe_clean=k0, probe_sem=s0, mode=mode
      )
    out = query[["model_id", "harness_id", "task_id"]].copy()
    fam, other = (("raw", "sem") if self.target == "raw" else ("sem", "raw"))
    out[f"pass_pow_k_{fam}"] = met["pass_pow_k_sem"]
    out[f"pass_at_k_{fam}"] = met["pass_at_k_sem"]
    out[f"wedge_{fam}"] = met["pass_at_k_sem"] - met["pass_pow_k_sem"]
    out[f"p1_{fam}"] = met["mu_mean"]
    for key in ("pass_pow_k", "pass_at_k", "wedge", "p1"):
      out[f"{key}_{other}"] = np.nan
    out["mu_mean"] = met["mu_mean"]
    return out

  @staticmethod
  def _compose_total_point(mix, k, k0, s0):
    n = mix.n
    rem = k - np.asarray(k0)
    if np.any(rem < 0):
      raise ValueError("mode='total' needs k >= K0.")
    f = pred._fresh(pred.point_mixture(np.ones(n)), mix, rem)
    all_ok = np.asarray(s0) == np.asarray(k0)
    any_ok = np.asarray(s0) >= 1
    return dict(
        pass_pow_k_sem=np.where(all_ok, f["pass_pow_k_sem"], 0.0),
        pass_at_k_sem=np.where(any_ok, 1.0, f["pass_at_k_sem"]),
        mu_mean=mix.mean(),
    )


def _logit(p):
  return math.log(p / (1 - p))


# ---------------------------------------------------------------------------
# 1. Empirical Pass@1 plug-in
# ---------------------------------------------------------------------------


class EmpiricalPassAt1PlugIn(BaselineModel):
  """Leaderboard Pass@1 per (model, harness), extrapolated as iid Bernoulli."""

  name = "EmpiricalPassAt1PlugIn"
  point_mass = True

  def fit(self, cells):
    _validate(cells)
    df, n, y = self._counts(cells)
    df = df.assign(_n=n, _y=y)
    tot = (y.sum() + 0.5) / (n.sum() + 1.0)
    self.global_rate = tot
    g = df.groupby(["model_id", "harness_id"])[["_y", "_n"]].sum()
    self.pair_rate = ((g["_y"] + 0.5) / (g["_n"] + 1.0)).to_dict()
    gm = df.groupby("model_id")[["_y", "_n"]].sum()
    self.model_rate = ((gm["_y"] + 0.5) / (gm["_n"] + 1.0)).to_dict()
    gh = df.groupby("harness_id")[["_y", "_n"]].sum()
    self.harness_rate = ((gh["_y"] + 0.5) / (gh["_n"] + 1.0)).to_dict()
    return self

  def _rate(self, m, h):
    key = (m, h)
    if key in self.pair_rate:
      return self.pair_rate[key]
    lg = _logit(self.global_rate)
    lm = _logit(self.model_rate.get(m, self.global_rate))
    lh = _logit(self.harness_rate.get(h, self.global_rate))
    return 1 / (1 + math.exp(-(lm + lh - lg)))

  def _mixture(self, query):
    p = [self._rate(str(m), str(h)) for m, h in zip(query.model_id, query.harness_id)]
    return pred.point_mixture(np.asarray(p))


# ---------------------------------------------------------------------------
# Torch IRT helpers
# ---------------------------------------------------------------------------


_DEFAULT_SIG = dict(theta=1.0, eta=1.0, nu=0.5, btilde=1.5, atilde=0.3)


class _AdditiveIRTMixin:
  """``a_i (theta_m + eta_h [+ nu_mh] - b_i)`` with the Hurdle identification."""

  use_nu = True

  def _irt_layout(self, extra: list[_Block] = ()):
    nm, nh, ni = len(self.model_ids), len(self.harness_ids), len(self.task_ids)
    self._qm = torch.tensor(contrast_basis(nm))
    self._qh = torch.tensor(contrast_basis(nh))
    self._qi = torch.tensor(contrast_basis(ni))
    blocks = [
        _Block("theta", nm - 1, "theta"),
        _Block("eta", nh - 1, "eta"),
        _Block("b0", 1, None),
        _Block("btilde", ni, "btilde"),
        _Block("atilde", ni - 1, "atilde"),
    ]
    if self.use_nu:
      blocks.append(_Block("nu", len(self.pair_ids), "nu"))
    return _Layout(blocks + list(extra))

  def _irt_logit(self, blk, m, h, i, p):
    theta = self._qm @ blk["theta"]
    eta = self._qh @ blk["eta"]
    b = blk["b0"][0] + blk["btilde"]
    a = torch.exp(self._qi @ blk["atilde"])
    lin = theta[m] + eta[h] - b[i]
    if self.use_nu:
      safe = torch.clamp(p, min=0)
      lin = lin + torch.where(p >= 0, blk["nu"][safe], torch.zeros(len(p)))
    return a[i] * lin

  def irt_params(self) -> dict[str, pd.Series]:
    blk = self.layout.unpack(self.x)
    return dict(
        theta=pd.Series((self._qm @ blk["theta"]).numpy(), index=self.model_ids),
        eta=pd.Series((self._qh @ blk["eta"]).numpy(), index=self.harness_ids),
        b=pd.Series((blk["b0"][0] + blk["btilde"]).numpy(), index=self.task_ids),
        a=pd.Series(torch.exp(self._qi @ blk["atilde"]).numpy(), index=self.task_ids),
    )


# ---------------------------------------------------------------------------
# 2. 2PL IRT on trial outcomes
# ---------------------------------------------------------------------------


class TwoPLIRT(_AdditiveIRTMixin, BaselineModel):
  """2PL Bernoulli IRT on every trial (binomial counts), iid extrapolation."""

  name = "TwoPLIRT"
  point_mass = True
  use_nu = True

  def __init__(self, target="raw", empirical_bayes=True, **kw):
    super().__init__(target, **kw)
    self.empirical_bayes = empirical_bayes

  def fit(self, cells):
    _validate(cells)
    df, n, y = self._counts(cells)
    self._index(df)
    self.layout = self._irt_layout()
    m, h, i, p = self._codes(df)
    nt, yt = torch.tensor(n), torch.tensor(y)

    def nll(blk):
      return -binomial_logpmf_logit(yt, nt, self._irt_logit(blk, m, h, i, p)).sum()

    x0 = torch.zeros(self.layout.size)
    x0[self.layout.slice("b0")] = -_logit((y.sum() + 0.5) / (n.sum() + 1))
    self.x, _, self.sigma = map_eb_fit(
        nll, self.layout, _DEFAULT_SIG, x0=x0, empirical_bayes=self.empirical_bayes, **self.eb_kw
    )
    return self

  def _mixture(self, query):
    m, h, i, p = self._codes(query)
    eta = self._irt_logit(self.layout.unpack(self.x), m, h, i, p)
    return pred.point_mixture(torch.sigmoid(eta).numpy())


# ---------------------------------------------------------------------------
# 3. Binarized backbone + scaffold IRT (arXiv:2604.00594)
# ---------------------------------------------------------------------------


class BinarizedBackboneScaffoldIRT(_AdditiveIRTMixin, BaselineModel):
  """Cell pass rate >= threshold -> 1; additive 2PL; Bernoulli extrapolation."""

  name = "BinarizedBackboneScaffoldIRT"
  point_mass = True
  use_nu = False

  def __init__(self, target="raw", threshold=0.5, empirical_bayes=True, **kw):
    super().__init__(target, **kw)
    self.threshold = threshold
    self.empirical_bayes = empirical_bayes

  def fit(self, cells):
    _validate(cells)
    df, n, y = self._counts(cells)
    self._index(df)
    self.layout = self._irt_layout()
    m, h, i, p = self._codes(df)
    yb = torch.tensor((y / n >= self.threshold).astype(np.float64))
    one = torch.ones(len(yb))

    def nll(blk):
      return -binomial_logpmf_logit(yb, one, self._irt_logit(blk, m, h, i, p)).sum()

    x0 = torch.zeros(self.layout.size)
    x0[self.layout.slice("b0")] = -_logit((yb.sum().item() + 0.5) / (len(yb) + 1))
    self.x, _, self.sigma = map_eb_fit(
        nll, self.layout, _DEFAULT_SIG, x0=x0, empirical_bayes=self.empirical_bayes, **self.eb_kw
    )
    return self

  def _mixture(self, query):
    m, h, i, p = self._codes(query)
    eta = self._irt_logit(self.layout.unpack(self.x), m, h, i, p)
    return pred.point_mixture(torch.sigmoid(eta).numpy())


# ---------------------------------------------------------------------------
# 4. Clamped Beta IRT (arXiv:2606.07616)
# ---------------------------------------------------------------------------


class ClampedBetaIRT(_AdditiveIRTMixin, BaselineModel):
  """Beta regression on clamped cell rates; Beta-moment extrapolation."""

  name = "ClampedBetaIRT"
  point_mass = False
  use_nu = False

  def __init__(self, target="raw", eps=0.05, predict_mode="beta",
               empirical_bayes=True, **kw):
    super().__init__(target, **kw)
    self.eps = eps
    self.predict_mode = predict_mode
    self.empirical_bayes = empirical_bayes
    if predict_mode == "bernoulli":
      self.point_mass = True

  def fit(self, cells):
    _validate(cells)
    df, n, y = self._counts(cells)
    self._index(df)
    self.layout = self._irt_layout([_Block("log_phi", 1, "free")])
    m, h, i, p = self._codes(df)
    ph = torch.tensor(np.clip(y / n, self.eps, 1 - self.eps))
    lp, l1p = torch.log(ph), torch.log1p(-ph)

    def nll(blk):
      eta = self._irt_logit(blk, m, h, i, p)
      phi = torch.exp(blk["log_phi"][0])
      a = torch.sigmoid(eta) * phi
      b = torch.sigmoid(-eta) * phi
      ll = (a - 1) * lp + (b - 1) * l1p - (
          torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(phi)
      )
      return -ll.sum()

    x0 = torch.zeros(self.layout.size)
    x0[self.layout.slice("b0")] = -_logit(float(ph.mean()))
    x0[self.layout.slice("log_phi")] = math.log(2.0)
    self.x, _, self.sigma = map_eb_fit(
        nll, self.layout, _DEFAULT_SIG, x0=x0, empirical_bayes=self.empirical_bayes, **self.eb_kw
    )
    self.phi = float(torch.exp(self.layout.unpack(self.x)["log_phi"][0]))
    return self

  def _mixture(self, query):
    m, h, i, p = self._codes(query)
    mu = torch.sigmoid(self._irt_logit(self.layout.unpack(self.x), m, h, i, p)).numpy()
    if self.predict_mode == "bernoulli":
      return pred.point_mixture(mu)
    return pred.beta_mixture(mu * self.phi, (1 - mu) * self.phi)


# ---------------------------------------------------------------------------
# 5. Hierarchical Binomial GLMM (HiBayES, arXiv:2505.05602)
# ---------------------------------------------------------------------------


class HierarchicalBinomialGLMM(BaselineModel):
  """Crossed random effects + Gauss-Hermite-integrated cell random intercept."""

  name = "HierarchicalBinomialGLMM"
  point_mass = False

  def __init__(self, target="raw", gh_nodes=20, empirical_bayes=True, **kw):
    super().__init__(target, **kw)
    self.gh_nodes = gh_nodes
    self.empirical_bayes = empirical_bayes

  def _linear(self, blk, m, h, i, p):
    theta = self._qm @ blk["theta"]
    eta = self._qh @ blk["eta"]
    safe = torch.clamp(p, min=0)
    nu = torch.where(p >= 0, blk["nu"][safe], torch.zeros(len(p)))
    return blk["c"][0] + theta[m] + eta[h] + blk["b"][i] + nu

  def fit(self, cells):
    _validate(cells)
    df, n, y = self._counts(cells)
    self._index(df)
    nm, nh, ni = len(self.model_ids), len(self.harness_ids), len(self.task_ids)
    self._qm = torch.tensor(contrast_basis(nm))
    self._qh = torch.tensor(contrast_basis(nh))
    self.layout = _Layout([
        _Block("c", 1, None),
        _Block("theta", nm - 1, "theta"),
        _Block("eta", nh - 1, "eta"),
        _Block("b", ni, "btilde"),
        _Block("nu", len(self.pair_ids), "nu"),
        _Block("log_sigma_cell", 1, "free"),
    ])
    m, h, i, p = self._codes(df)
    nt, yt = torch.tensor(n), torch.tensor(y)
    z, w = pred.gauss_hermite_normal(self.gh_nodes)
    zt, lw = torch.tensor(z), torch.log(torch.tensor(w))

    def nll(blk):
      lin = self._linear(blk, m, h, i, p)
      sc = torch.exp(blk["log_sigma_cell"][0])
      eta = lin[:, None] + sc * zt[None, :]
      ll = binomial_logpmf_logit(yt[:, None], nt[:, None], eta) + lw[None, :]
      return -torch.logsumexp(ll, dim=1).sum()

    x0 = torch.zeros(self.layout.size)
    x0[self.layout.slice("c")] = _logit((y.sum() + 0.5) / (n.sum() + 1))
    self.x, _, self.sigma = map_eb_fit(
        nll, self.layout, dict(theta=1.0, eta=1.0, btilde=1.5, nu=0.5), x0=x0,
        empirical_bayes=self.empirical_bayes, **self.eb_kw,
    )
    blk = self.layout.unpack(self.x)
    self.sigma_cell = float(torch.exp(blk["log_sigma_cell"][0]))
    return self

  def _mixture(self, query):
    m, h, i, p = self._codes(query)
    blk = self.layout.unpack(self.x)
    lin = self._linear(blk, m, h, i, p).numpy()
    unseen = (p < 0).numpy()
    sd = np.sqrt(self.sigma_cell**2 + np.where(unseen, self.sigma["nu"] ** 2, 0.0))
    z, w = pred.gauss_hermite_normal(self.gh_nodes)
    nodes = 1 / (1 + np.exp(-(lin[:, None] + sd[:, None] * z[None, :])))
    return pred.point_mixture(nodes, log_w=np.broadcast_to(np.log(w), nodes.shape))


# ---------------------------------------------------------------------------
# 6. Single-harness Beta-Binomial (arXiv:2510.05197)
# ---------------------------------------------------------------------------


class SingleHarnessBetaBinomial(BaselineModel):
  """Per-agent pooled Beta-Binomial over tasks (no harness sharing, no hurdle)."""

  name = "SingleHarnessBetaBinomial"
  point_mass = False

  def __init__(self, target="raw", prior_sd=3.0, **kw):
    super().__init__(target, **kw)
    self.prior_sd = prior_sd

  def _fit_groups(self, keys, n, y):
    """MAP of ``(logit mu, logit rho)`` per group, weak ``N(0, prior_sd^2)``."""
    uniq = sorted(set(keys))
    gi = {k: j for j, k in enumerate(uniq)}
    g = torch.tensor([gi[k] for k in keys])
    nt, yt = torch.tensor(n), torch.tensor(y)
    x0 = torch.zeros(len(uniq), 2)
    sd = self.prior_sd

    def f(v):
      v = v.view(-1, 2)
      ll = beta_binomial_logpmf(yt, nt, v[g, 0], v[g, 1]).sum()
      return -ll + 0.5 * (v**2).sum() / sd**2

    x = _lbfgs(f, x0.flatten()).view(-1, 2).numpy()
    return {k: x[j] for k, j in gi.items()}

  def fit(self, cells):
    _validate(cells)
    df, n, y = self._counts(cells)
    self._index(df)
    pairs = list(zip(df.model_id.astype(str), df.harness_id.astype(str)))
    self.pair_par = self._fit_groups(pairs, n, y)
    self.model_par = self._fit_groups(list(df.model_id.astype(str)), n, y)
    self.global_par = self._fit_groups(["all"] * len(df), n, y)["all"]
    return self

  def _mixture(self, query):
    a, b = [], []
    for m, h in zip(query.model_id.astype(str), query.harness_id.astype(str)):
      par = self.pair_par.get((m, h), self.model_par.get(m, self.global_par))
      mu = 1 / (1 + math.exp(-par[0]))
      phi = math.exp(-par[1])
      a.append(mu * phi)
      b.append((1 - mu) * phi)
    return pred.beta_mixture(np.asarray(a), np.asarray(b))


ALL_BASELINES = (
    EmpiricalPassAt1PlugIn,
    TwoPLIRT,
    BinarizedBackboneScaffoldIRT,
    ClampedBetaIRT,
    HierarchicalBinomialGLMM,
    SingleHarnessBetaBinomial,
)

#: Registry ``name -> class`` for Phase-3 evaluation loops.
BASELINES = {cls.name: cls for cls in ALL_BASELINES}

#: Faster constructor arguments for many refits (Phase-3 folds). Measured
#: differences to the defaults are in ``phase2_synthetic_summary.json``
#: (key ``fast_preset``).
FAST_KWARGS = {
    "EmpiricalPassAt1PlugIn": {},
    "TwoPLIRT": dict(eb_iters=10, eb_tol=1e-2),
    "BinarizedBackboneScaffoldIRT": dict(eb_iters=10, eb_tol=1e-2),
    "ClampedBetaIRT": dict(eb_iters=10, eb_tol=1e-2),
    "HierarchicalBinomialGLMM": dict(eb_iters=10, eb_tol=1e-2, gh_nodes=16),
    "SingleHarnessBetaBinomial": {},
}
