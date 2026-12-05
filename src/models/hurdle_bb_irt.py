"""Hurdle Beta-Binomial IRT (``Hurdle-BB-IRT``) for agent reliability.

Cell data: one row per ``(model m, harness h, task i)`` with ``K_total`` trials,
``K_clean <= K_total`` Stage-1 survivors (no operational exception) and
``S_sem <= K_clean`` semantic successes among survivors. Raw successes equal
``S_sem`` because an aborted trial scores 0.

Stage 1 (operational survival), all cells:

    K_clean ~ Binomial(K_total, s_mhi)
    logit s_mhi = c_s + alpha_m + beta_h + gamma_i + u_mh

Stage 2 (semantic solve and dispersion), cells with ``K_clean >= 1``:

    S_sem ~ BetaBinomial(K_clean, mu phi, (1 - mu) phi),  phi = (1 - rho) / rho
    logit mu_mhi  = a_i (theta_m + eta_h + nu_mh - b_i),  a_i = exp(atilde_i)
    logit rho_mhi = rho_0 + kappa_m + zeta_h + delta_i

Identification: ``sum_m theta_m = 0``, ``sum_h eta_h = 0``, ``sum_i atilde_i = 0``,
and sum-to-zero for ``alpha, beta, gamma, kappa, zeta, delta`` and ``btilde``.
Hard constraints use an orthonormal contrast basis ``Q`` (``x = Q x_free``), so
the Gaussian prior on the free coordinates equals the constrained Gaussian prior
on ``x`` and the Laplace Hessian stays non-singular. The intercepts ``c_s``,
``b_0`` (``b_i = b_0 + btilde_i``) and ``rho_0`` carry the global levels, which
removes intercept-vs-mean ridges (this matters for NUTS mixing).

Priors: ``N(0, sigma_g^2)`` per group ``g``. Group scales use Laplace-EM
empirical Bayes: maximize the MAP, take the Laplace covariance ``Sigma``, set
``sigma_g^2 = (||x_g||^2 + tr Sigma_gg) / n_g``, repeat.

Numerics: all log-likelihoods use ``logsigmoid`` and ``lgamma`` in float64.
``log(mu phi) = logsigmoid(eta_mu) - eta_rho`` and
``log((1-mu) phi) = logsigmoid(-eta_mu) - eta_rho``. No epsilon clamping is
applied anywhere, so 0/K and K/K cells keep finite values and gradients.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from src.models import predictive as pred
from src.models.predictive import (  # re-exported for convenience
    theoretical_raw_pass_pow_k,
    theoretical_rho_raw,
)

__all__ = [
    "HurdleConfig",
    "HurdleBetaBinomialIRT",
    "beta_binomial_logpmf",
    "theoretical_rho_raw",
    "theoretical_raw_pass_pow_k",
    "REQUIRED_COLUMNS",
]

torch.set_default_dtype(torch.float64)

REQUIRED_COLUMNS = (
    "model_id",
    "harness_id",
    "task_id",
    "K_total",
    "K_clean",
    "S_sem",
)


# ---------------------------------------------------------------------------
# Likelihood primitives
# ---------------------------------------------------------------------------


def beta_binomial_logpmf(
    s: torch.Tensor, n: torch.Tensor, eta_mu: torch.Tensor, eta_rho: torch.Tensor
) -> torch.Tensor:
  """Exact Beta-Binomial log-pmf in the ``(logit mu, logit rho)`` coordinates.

  ``log C(n, s) + log B(s + a, n - s + b) - log B(a, b)`` with
  ``a = mu phi``, ``b = (1 - mu) phi``, ``phi = (1 - rho) / rho``.
  Finite for every finite ``eta_mu``, ``eta_rho`` and every ``0 <= s <= n``.
  """
  log_a = F.logsigmoid(eta_mu) - eta_rho
  log_b = F.logsigmoid(-eta_mu) - eta_rho
  a = torch.exp(log_a)
  b = torch.exp(log_b)
  # log Gamma(a + b) with a + b = phi = exp(-eta_rho).
  ab = torch.exp(-eta_rho)
  log_choose = (
      torch.lgamma(n + 1.0) - torch.lgamma(s + 1.0) - torch.lgamma(n - s + 1.0)
  )
  return (
      log_choose
      + torch.lgamma(s + a)
      + torch.lgamma(n - s + b)
      - torch.lgamma(n + ab)
      - torch.lgamma(a)
      - torch.lgamma(b)
      + torch.lgamma(ab)
  )


def binomial_logpmf_logit(k, n, eta):
  log_choose = torch.lgamma(n + 1.0) - torch.lgamma(k + 1.0) - torch.lgamma(
      n - k + 1.0
  )
  return log_choose + k * F.logsigmoid(eta) + (n - k) * F.logsigmoid(-eta)


def contrast_basis(n: int) -> np.ndarray:
  """Orthonormal ``(n, n-1)`` basis of the sum-to-zero subspace (Helmert)."""
  if n <= 1:
    return np.zeros((n, 0))
  q = np.zeros((n, n - 1))
  for j in range(1, n):
    q[:j, j - 1] = 1.0
    q[j, j - 1] = -float(j)
    q[:, j - 1] /= math.sqrt(j * (j + 1))
  return q


# ---------------------------------------------------------------------------
# Parameter layout
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _Block:
  name: str
  size: int
  group: str | None  # prior group name (None -> fixed intercept prior)
  offset: int = 0


class _Layout:
  """Named blocks inside one flat parameter vector."""

  def __init__(self, blocks: list[_Block]):
    off = 0
    self.blocks = {}
    for b in blocks:
      b.offset = off
      off += b.size
      self.blocks[b.name] = b
    self.size = off

  def slice(self, name: str) -> slice:
    b = self.blocks[name]
    return slice(b.offset, b.offset + b.size)

  def unpack(self, vec):
    return {n: vec[self.slice(n)] for n in self.blocks}


STAGE1_GROUPS = ("alpha", "beta", "gamma", "u")
STAGE2_GROUPS = ("theta", "eta", "nu", "btilde", "atilde", "kappa", "zeta", "delta")


@dataclasses.dataclass
class HurdleConfig:
  """Hyperparameters and fitting controls.

  Attributes:
    sigma_init: initial prior scale per group.
    intercept_sd: prior sd of the intercepts ``c_s``, ``b_0``, ``rho_0``.
    empirical_bayes: run Laplace-EM updates of the group scales.
    eb_groups: groups whose scale is learned (others stay at ``sigma_init``).
    eb_iters, eb_tol: EM iteration cap and relative-change tolerance.
    sigma_bounds: clip range for learned scales.
    gh_nodes: Gauss-Hermite nodes for integrating Gaussian effects.
    newton_steps: Newton refinements after the last L-BFGS run (exact Hessian).
      Empirical-Bayes iterations use L-BFGS only (one Hessian per iteration
      for the Laplace covariance); the Newton polish runs once at the end.
    lbfgs_tol_grad: L-BFGS gradient tolerance inside the EB loop.
  """

  sigma_init: dict[str, float] = dataclasses.field(
      default_factory=lambda: dict(
          alpha=1.0,
          beta=1.0,
          gamma=1.0,
          u=0.5,
          theta=1.0,
          eta=1.0,
          nu=0.5,
          btilde=1.5,
          atilde=0.3,
          kappa=0.7,
          zeta=0.7,
          delta=0.7,
      )
  )
  intercept_sd: float = 5.0
  empirical_bayes: bool = True
  eb_groups: tuple[str, ...] = STAGE1_GROUPS + STAGE2_GROUPS
  eb_iters: int = 30
  eb_tol: float = 2e-3
  sigma_bounds: tuple[float, float] = (0.03, 5.0)
  gh_nodes: int = 24
  lbfgs_max_iter: int = 500
  newton_steps: int = 3
  lbfgs_tol_grad: float = 1e-7

  @classmethod
  def fast(cls, **overrides) -> "HurdleConfig":
    """Faster preset for many refits (Phase-3 leave-one-pair-out folds).

    ``eb_iters=10``, ``eb_tol=1e-2``, ``lbfgs_tol_grad=1e-5``, ``newton_steps=2``.
    The final Newton polish still runs at the final scales, so the MAP is
    exact for those scales; only the EB scales stop earlier. See
    ``outputs/phase2/phase2_synthetic_summary.json`` key ``fast_preset`` for the
    measured difference to the default on the real 2-core.
    """
    base = dict(eb_iters=10, eb_tol=1e-2, lbfgs_tol_grad=1e-5, newton_steps=2)
    base.update(overrides)
    return cls(**base)


# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _Data:
  m: torch.Tensor
  h: torch.Tensor
  i: torch.Tensor
  p: torch.Tensor
  k_total: torch.Tensor
  k_clean: torch.Tensor
  s_sem: torch.Tensor


def _validate(df: pd.DataFrame):
  missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
  if missing:
    raise ValueError(f"cells DataFrame is missing columns {missing}")
  kt, kc, s = (df[c].to_numpy() for c in ("K_total", "K_clean", "S_sem"))
  if np.any(kc > kt) or np.any(s > kc) or np.any(s < 0) or np.any(kc < 0):
    raise ValueError("Need 0 <= S_sem <= K_clean <= K_total in every cell.")
  if "S_raw" in df.columns and not np.array_equal(df["S_raw"].to_numpy(), s):
    raise ValueError("S_raw must equal S_sem (Z = 0 implies Y = 0).")


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class HurdleBetaBinomialIRT:
  """Two-stage hurdle Beta-Binomial IRT with MAP + Laplace inference.

  Typical use::

      model = HurdleBetaBinomialIRT().fit(cells_df)
      out = model.predict(query_df, k=5)                       # cold start
      out = model.predict(query_df, k=5, probe=probe_df)       # probed
      ci = model.predict_interval(query_df, k=5, level=0.95)   # Laplace CI
  """

  def __init__(self, config: HurdleConfig | None = None, seed: int = 0):
    self.config = config or HurdleConfig()
    self.seed = seed
    self.fitted = False

  # ----------------------------------------------------------------- indexing
  def _build_index(self, df: pd.DataFrame):
    self.model_ids = sorted(df["model_id"].astype(str).unique())
    self.harness_ids = sorted(df["harness_id"].astype(str).unique())
    self.task_ids = sorted(df["task_id"].astype(str).unique())
    self._m_idx = {k: j for j, k in enumerate(self.model_ids)}
    self._h_idx = {k: j for j, k in enumerate(self.harness_ids)}
    self._i_idx = {k: j for j, k in enumerate(self.task_ids)}
    pairs = sorted(
        set(zip(df["model_id"].astype(str), df["harness_id"].astype(str)))
    )
    self.pair_ids = pairs
    self._p_idx = {k: j for j, k in enumerate(pairs)}
    nm, nh, ni, npair = len(self.model_ids), len(self.harness_ids), len(
        self.task_ids
    ), len(pairs)
    self.n_models, self.n_harnesses, self.n_tasks, self.n_pairs = nm, nh, ni, npair
    self._qm = torch.tensor(contrast_basis(nm))
    self._qh = torch.tensor(contrast_basis(nh))
    self._qi = torch.tensor(contrast_basis(ni))
    self.layout1 = _Layout([
        _Block("c_s", 1, None),
        _Block("alpha", nm - 1, "alpha"),
        _Block("beta", nh - 1, "beta"),
        _Block("gamma", ni - 1, "gamma"),
        _Block("u", npair, "u"),
    ])
    self.layout2 = _Layout([
        _Block("theta", nm - 1, "theta"),
        _Block("eta", nh - 1, "eta"),
        _Block("nu", npair, "nu"),
        _Block("b0", 1, None),
        _Block("btilde", ni - 1, "btilde"),
        _Block("atilde", ni - 1, "atilde"),
        _Block("rho0", 1, None),
        _Block("kappa", nm - 1, "kappa"),
        _Block("zeta", nh - 1, "zeta"),
        _Block("delta", ni - 1, "delta"),
    ])

  def _encode(self, df: pd.DataFrame, need_counts: bool = True) -> _Data:
    m = torch.tensor([self._m_idx[str(x)] for x in df["model_id"]])
    h = torch.tensor([self._h_idx[str(x)] for x in df["harness_id"]])
    i = torch.tensor([self._i_idx[str(x)] for x in df["task_id"]])
    p = torch.tensor([
        self._p_idx.get((str(a), str(b)), -1)
        for a, b in zip(df["model_id"], df["harness_id"])
    ])
    if need_counts:
      kt = torch.tensor(df["K_total"].to_numpy(dtype=np.float64))
      kc = torch.tensor(df["K_clean"].to_numpy(dtype=np.float64))
      s = torch.tensor(df["S_sem"].to_numpy(dtype=np.float64))
    else:
      kt = kc = s = torch.zeros(len(df))
    return _Data(m, h, i, p, kt, kc, s)

  # ------------------------------------------------------- linear predictors
  def _full_effects(self, blk1=None, blk2=None) -> dict[str, torch.Tensor]:
    out = {}
    if blk1 is not None:
      out["c_s"] = blk1["c_s"][0]
      out["alpha"] = self._qm @ blk1["alpha"]
      out["beta"] = self._qh @ blk1["beta"]
      out["gamma"] = self._qi @ blk1["gamma"]
      out["u"] = blk1["u"]
    if blk2 is not None:
      out["theta"] = self._qm @ blk2["theta"]
      out["eta"] = self._qh @ blk2["eta"]
      out["nu"] = blk2["nu"]
      out["b"] = blk2["b0"][0] + self._qi @ blk2["btilde"]
      out["a"] = torch.exp(self._qi @ blk2["atilde"])
      out["rho0"] = blk2["rho0"][0]
      out["kappa"] = self._qm @ blk2["kappa"]
      out["zeta"] = self._qh @ blk2["zeta"]
      out["delta"] = self._qi @ blk2["delta"]
    return out

  @staticmethod
  def _pair_vals(vec, p):
    safe = torch.clamp(p, min=0)
    return torch.where(p >= 0, vec[safe], torch.zeros_like(safe, dtype=vec.dtype))

  def _eta_s(self, eff, d: _Data):
    return (
        eff["c_s"]
        + eff["alpha"][d.m]
        + eff["beta"][d.h]
        + eff["gamma"][d.i]
        + self._pair_vals(eff["u"], d.p)
    )

  def _eta_mu(self, eff, d: _Data, nu_extra=None):
    lin = eff["theta"][d.m] + eff["eta"][d.h] + self._pair_vals(eff["nu"], d.p)
    lin = lin - eff["b"][d.i]
    if nu_extra is not None:
      lin = lin[:, None] + nu_extra
      return eff["a"][d.i][:, None] * lin
    return eff["a"][d.i] * lin

  def _eta_rho(self, eff, d: _Data):
    return eff["rho0"] + eff["kappa"][d.m] + eff["zeta"][d.h] + eff["delta"][d.i]

  # ---------------------------------------------------------------- objectives
  def _neg_log_post1(self, vec, d: _Data, sig: dict[str, float]):
    blk = self.layout1.unpack(vec)
    eff = self._full_effects(blk1=blk)
    ll = binomial_logpmf_logit(d.k_clean, d.k_total, self._eta_s(eff, d)).sum()
    return -ll + self._neg_log_prior(blk, self.layout1, sig)

  def _neg_log_post2(self, vec, d: _Data, sig: dict[str, float]):
    blk = self.layout2.unpack(vec)
    eff = self._full_effects(blk2=blk)
    ll = beta_binomial_logpmf(
        d.s_sem, d.k_clean, self._eta_mu(eff, d), self._eta_rho(eff, d)
    ).sum()
    return -ll + self._neg_log_prior(blk, self.layout2, sig)

  def _neg_log_prior(self, blk, layout: _Layout, sig):
    tot = 0.0
    for name, b in layout.blocks.items():
      sd = self.config.intercept_sd if b.group is None else sig[b.group]
      tot = tot + 0.5 * (blk[name] ** 2).sum() / sd**2
    return tot

  # ------------------------------------------------------------------ fitting
  def _map(self, f, x0: torch.Tensor, newton_steps: int = 0,
           tol_grad: float | None = None) -> torch.Tensor:
    x = x0.clone().requires_grad_(True)
    opt = torch.optim.LBFGS(
        [x],
        lr=1.0,
        max_iter=self.config.lbfgs_max_iter,
        tolerance_grad=self.config.lbfgs_tol_grad if tol_grad is None else tol_grad,
        tolerance_change=1e-14,
        history_size=50,
        line_search_fn="strong_wolfe",
    )

    def closure():
      opt.zero_grad()
      loss = f(x)
      loss.backward()
      return loss

    for _ in range(4):
      opt.step(closure)
    x = x.detach()
    # Newton polish with the exact Hessian (objective is smooth and convex
    # near the mode); backtracking guarantees monotone decrease.
    for _ in range(newton_steps):
      g = torch.func.grad(f)(x)
      hmat = torch.func.hessian(f)(x)
      try:
        step = torch.linalg.solve(hmat, g)
      except RuntimeError:
        break
      fx = f(x)
      t = 1.0
      while t > 1e-4:
        xn = x - t * step
        if f(xn) <= fx:
          x = xn
          break
        t *= 0.5
    return x

  def _laplace_cov(self, f, x):
    hmat = torch.func.hessian(f)(x)
    hmat = 0.5 * (hmat + hmat.T)
    return torch.linalg.inv(hmat), hmat

  def fit(self, cells: pd.DataFrame, verbose: bool = False):
    """Fit both stages by MAP with Laplace-EM empirical Bayes group scales."""
    _validate(cells)
    cells = cells.reset_index(drop=True)
    self._build_index(cells)
    d_all = self._encode(cells)
    keep2 = d_all.k_clean >= 1
    d2 = _Data(*(getattr(d_all, f.name)[keep2] for f in dataclasses.fields(_Data)))
    self._d1, self._d2 = d_all, d2
    self.sigma = dict(self.config.sigma_init)
    lo, hi = self.config.sigma_bounds
    x1 = torch.zeros(self.layout1.size)
    x2 = torch.zeros(self.layout2.size)
    # Data-driven intercept starts.
    surv = (d_all.k_clean.sum() + 0.5) / (d_all.k_total.sum() + 1.0)
    x1[self.layout1.slice("c_s")] = math.log(surv / (1 - surv))
    solve = (d2.s_sem.sum() + 0.5) / (d2.k_clean.sum() + 1.0)
    x2[self.layout2.slice("b0")] = -math.log(solve / (1 - solve))
    self.eb_trace = []
    n_iter = self.config.eb_iters if self.config.empirical_bayes else 0
    for it in range(n_iter):
      sig = dict(self.sigma)
      f1 = lambda v, sig=sig: self._neg_log_post1(v, d_all, sig)
      f2 = lambda v, sig=sig: self._neg_log_post2(v, d2, sig)
      x1 = self._map(f1, x1)
      x2 = self._map(f2, x2)
      cov1, _ = self._laplace_cov(f1, x1)
      cov2, _ = self._laplace_cov(f2, x2)
      new = dict(self.sigma)
      for layout, x, cov in ((self.layout1, x1, cov1), (self.layout2, x2, cov2)):
        for name, b in layout.blocks.items():
          if b.group is None or b.group not in self.config.eb_groups:
            continue
          if b.size == 0:
            continue
          sl = layout.slice(name)
          ss = float((x[sl] ** 2).sum() + torch.diagonal(cov)[sl].sum())
          new[b.group] = float(np.clip(math.sqrt(ss / b.size), lo, hi))
      rel = max(abs(new[g] - self.sigma[g]) / self.sigma[g] for g in new)
      self.sigma = new
      self.eb_trace.append(dict(self.sigma))
      if verbose:
        print(f"EB iter {it}: rel change {rel:.4f} sigma={self.sigma}")
      if rel < self.config.eb_tol:
        break
    # Final MAP at the final scales: L-BFGS to a tight tolerance, then an
    # exact-Hessian Newton polish, then the Laplace covariance.
    sig = dict(self.sigma)
    f1 = lambda v: self._neg_log_post1(v, d_all, sig)
    f2 = lambda v: self._neg_log_post2(v, d2, sig)
    x1 = self._map(f1, x1, newton_steps=self.config.newton_steps, tol_grad=1e-9)
    x2 = self._map(f2, x2, newton_steps=self.config.newton_steps, tol_grad=1e-9)
    cov1, _ = self._laplace_cov(f1, x1)
    cov2, _ = self._laplace_cov(f2, x2)
    self.x1, self.x2 = x1, x2
    self.cov1, self.cov2 = cov1, cov2
    self._f1 = lambda v: self._neg_log_post1(v, d_all, dict(self.sigma))
    self._f2 = lambda v: self._neg_log_post2(v, d2, dict(self.sigma))
    self.fitted = True
    return self

  # ------------------------------------------------------------ inspection
  def effects(self, x1=None, x2=None) -> dict[str, torch.Tensor]:
    x1 = self.x1 if x1 is None else x1
    x2 = self.x2 if x2 is None else x2
    return self._full_effects(self.layout1.unpack(x1), self.layout2.unpack(x2))

  def get_params(self) -> dict[str, Any]:
    """Point estimates as labeled ``pd.Series`` plus learned group scales."""
    eff = {k: v.detach().numpy() for k, v in self.effects().items()}
    pair_index = pd.MultiIndex.from_tuples(
        self.pair_ids, names=["model_id", "harness_id"]
    )
    out = {
        "theta": pd.Series(eff["theta"], index=self.model_ids),
        "eta": pd.Series(eff["eta"], index=self.harness_ids),
        "nu": pd.Series(eff["nu"], index=pair_index),
        "b": pd.Series(eff["b"], index=self.task_ids),
        "a": pd.Series(eff["a"], index=self.task_ids),
        "kappa": pd.Series(eff["kappa"], index=self.model_ids),
        "zeta": pd.Series(eff["zeta"], index=self.harness_ids),
        "delta": pd.Series(eff["delta"], index=self.task_ids),
        "alpha": pd.Series(eff["alpha"], index=self.model_ids),
        "beta": pd.Series(eff["beta"], index=self.harness_ids),
        "gamma": pd.Series(eff["gamma"], index=self.task_ids),
        "u": pd.Series(eff["u"], index=pair_index),
        "c_s": float(eff["c_s"]),
        "rho0": float(eff["rho0"]),
        "sigma": dict(self.sigma),
    }
    return out

  def gradient_check(self) -> dict[str, float]:
    """Loss and gradient finiteness at the fitted MAP (Gate 2B helper)."""
    res = {}
    for name, f, x in (("stage1", self._f1, self.x1), ("stage2", self._f2, self.x2)):
      xx = x.clone().requires_grad_(True)
      loss = f(xx)
      (g,) = torch.autograd.grad(loss, xx)
      res[f"{name}_loss_finite"] = bool(torch.isfinite(loss))
      res[f"{name}_n_nan_grad"] = int((~torch.isfinite(g)).sum())
      res[f"{name}_grad_norm"] = float(g.norm())
    return res

  # ------------------------------------------------------------ prediction
  def _query_data(self, query: pd.DataFrame) -> _Data:
    for col, idx, nm in (
        ("model_id", self._m_idx, "model"),
        ("harness_id", self._h_idx, "harness"),
        ("task_id", self._i_idx, "task"),
    ):
      unknown = set(query[col].astype(str)) - set(idx)
      if unknown:
        raise KeyError(
            f"Unseen {nm} ids {sorted(unknown)[:5]}; Hurdle-BB-IRT needs every"
            " model, harness and task in the training cells."
        )
    return self._encode(query, need_counts=False)

  def _mixtures(
      self, d: _Data, x1=None, x2=None, integrate_pair_effect: bool = True,
      pair_z=None,
  ):
    """Survival and semantic mixtures per query cell.

    ``pair_z = (z_u, z_nu)`` (per-cell standard-normal draws, shared by the
    cells of one unseen pair) replaces Gauss-Hermite integration by one draw of
    the unseen pair effects. ``predict_interval`` uses it so that intervals for
    cold-start cells cover the realized pair effect, not only its mean.
    """
    eff = self.effects(x1, x2)
    eta_s = self._eta_s(eff, d).detach().numpy()
    eta_rho = self._eta_rho(eff, d).detach().numpy()
    unseen = (d.p < 0).numpy()
    z, w = pred.gauss_hermite_normal(self.config.gh_nodes)
    logw = np.log(w)
    if pair_z is not None:
      zu = np.where(unseen, pair_z[0], 0.0)
      znu = np.where(unseen, pair_z[1], 0.0)
      eta_s = eta_s + self.sigma["u"] * zu
      extra = torch.tensor(self.sigma["nu"] * znu)[:, None]
      eta_mu = self._eta_mu(eff, d, nu_extra=extra).detach().numpy()[:, 0]
      la = -np.logaddexp(0.0, -eta_mu) - eta_rho
      lb = -np.logaddexp(0.0, eta_mu) - eta_rho
      return (pred.point_mixture(1.0 / (1.0 + np.exp(-eta_s))),
              pred.beta_mixture(np.exp(la), np.exp(lb)))
    if integrate_pair_effect and unseen.any():
      su, snu = self.sigma["u"], self.sigma["nu"]
      zz = np.where(unseen[:, None], z[None, :], 0.0)
      lw = np.where(
          unseen[:, None], logw[None, :], np.where(np.arange(len(z)) == 0, 0.0, -np.inf)
      )
      s_nodes = 1.0 / (1.0 + np.exp(-(eta_s[:, None] + su * zz)))
      eta_mu = self._eta_mu(eff, d, nu_extra=torch.tensor(snu * zz)).detach().numpy()
      log_phi = -eta_rho[:, None]
      la = -np.logaddexp(0.0, -eta_mu) + log_phi
      lb = -np.logaddexp(0.0, eta_mu) + log_phi
      mix_s = pred.point_mixture(s_nodes, log_w=lw)
      mix_p = pred.beta_mixture(np.exp(la), np.exp(lb), log_w=lw)
    else:
      eta_mu = self._eta_mu(eff, d).detach().numpy()
      la = -np.logaddexp(0.0, -eta_mu) - eta_rho
      lb = -np.logaddexp(0.0, eta_mu) - eta_rho
      mix_s = pred.point_mixture(1.0 / (1.0 + np.exp(-eta_s)))
      mix_p = pred.beta_mixture(np.exp(la), np.exp(lb))
    return mix_s, mix_p

  def predict(
      self,
      query: pd.DataFrame,
      k: int,
      probe: pd.DataFrame | None = None,
      mode: str = "fresh",
      integrate_pair_effect: bool = True,
  ) -> pd.DataFrame:
    """Closed-form Pass^k, Pass@k and wedge for each query cell.

    Args:
      query: rows with ``model_id, harness_id, task_id``. Pairs absent from the
        training cells are cold-start pairs (``u = nu = 0`` a priori).
      k: number of deployment runs.
      probe: optional frame aligned row-by-row with ``query`` holding
        ``K0_total, K0_clean, S0_sem`` probe counts (probed prediction).
      mode: ``"fresh"`` or ``"total"`` (see ``predictive.compose_metrics``).
      integrate_pair_effect: for cold-start pairs, integrate ``u ~ N(0,
        sigma_u^2)`` and ``nu ~ N(0, sigma_nu^2)`` by Gauss-Hermite. With a
        probe this gives the exact posterior over the pair effect. ``False``
        gives the plug-in single-Beta / point-``s`` predictor.

    Returns:
      ``query`` columns plus ``pass_pow_k_{raw,sem}``, ``pass_at_k_{raw,sem}``,
      ``wedge_{raw,sem}``, ``p1_{raw,sem}``, ``s_mean``, ``mu_mean``,
      ``rho_sem``, ``rho_raw``.
    """
    self._check_fitted()
    query = query.reset_index(drop=True)
    d = self._query_data(query)
    mix_s, mix_p = self._mixtures(d, integrate_pair_effect=integrate_pair_effect)
    kw = {}
    if probe is not None:
      probe = probe.reset_index(drop=True)
      kw = dict(
          probe_total=probe["K0_total"].to_numpy(),
          probe_clean=probe["K0_clean"].to_numpy(),
          probe_sem=probe["S0_sem"].to_numpy(),
      )
    met = pred.compose_metrics(mix_s, mix_p, k, mode=mode, **kw)
    out = query[["model_id", "harness_id", "task_id"]].copy()
    for key, val in met.items():
      out[key] = val
    eff = self.effects()
    rho = torch.sigmoid(self._eta_rho(eff, d)).detach().numpy()
    out["rho_sem"] = rho
    out["rho_raw"] = theoretical_rho_raw(rho, out["mu_mean"], out["s_mean"])
    out["pair_seen"] = (d.p >= 0).numpy()
    return out

  def predict_cold_start(self, m, h, i, k: int, **kw) -> dict[str, float]:
    """Single-cell cold-start (``K0 = 0``) prediction."""
    q = pd.DataFrame({"model_id": [m], "harness_id": [h], "task_id": [i]})
    return self.predict(q, k, **kw).iloc[0].to_dict()

  def predict_probed(
      self, m, h, i, k: int, k0_total: int, k0_clean: int, s0_sem: int,
      mode: str = "fresh", **kw,
  ) -> dict[str, float]:
    """Single-cell probed prediction after ``K0`` observed probe runs.

    ``mode="fresh"`` predicts ``k`` new runs. ``mode="total"`` predicts the
    ``k`` runs that include the probe runs.
    """
    q = pd.DataFrame({"model_id": [m], "harness_id": [h], "task_id": [i]})
    probe = pd.DataFrame(
        {"K0_total": [k0_total], "K0_clean": [k0_clean], "S0_sem": [s0_sem]}
    )
    return self.predict(q, k, probe=probe, mode=mode, **kw).iloc[0].to_dict()

  def sample_posterior(self, n_draws: int, seed: int | None = None):
    """Laplace draws of the two flat parameter vectors."""
    self._check_fitted()
    g = torch.Generator().manual_seed(self.seed if seed is None else seed)
    out = []
    for x, cov in ((self.x1, self.cov1), (self.x2, self.cov2)):
      ch = torch.linalg.cholesky(0.5 * (cov + cov.T))
      z = torch.randn(n_draws, len(x), generator=g)
      out.append(x[None, :] + z @ ch.T)
    return out

  def predict_interval(
      self,
      query: pd.DataFrame,
      k: int,
      level: float = 0.95,
      n_draws: int = 400,
      probe: pd.DataFrame | None = None,
      mode: str = "fresh",
      metrics: Iterable[str] = ("pass_pow_k_raw", "pass_pow_k_sem",
                                "pass_at_k_raw", "pass_at_k_sem"),
      seed: int | None = None,
      draws=None,
      sample_pair_effects: bool = True,
  ) -> pd.DataFrame:
    """Laplace posterior mean and equal-tailed credible interval per cell.

    For cold-start pairs, ``sample_pair_effects=True`` draws ``u_mh`` and
    ``nu_mh`` from their priors once per posterior draw and pair, so the
    interval targets the realized cell value. ``False`` integrates them out
    (interval for the pair-averaged value). With a ``probe``, unseen pair
    effects are always integrated by Gauss-Hermite so the probe re-weights
    them (the Phase-3 protocol refits on the probe, so probed pairs are seen).
    """
    if probe is not None:
      sample_pair_effects = False
    self._check_fitted()
    query = query.reset_index(drop=True)
    d = self._query_data(query)
    x1s, x2s = self.sample_posterior(n_draws, seed) if draws is None else draws
    unseen_keys = [
        (a, b) if p < 0 else None
        for a, b, p in zip(query.model_id, query.harness_id, d.p.numpy())
    ]
    uniq = sorted({k for k in unseen_keys if k is not None})
    key_idx = np.array([uniq.index(k) if k is not None else 0
                        for k in unseen_keys]) if uniq else None
    rng = np.random.default_rng(self.seed if seed is None else seed)
    kw = {}
    if probe is not None:
      probe = probe.reset_index(drop=True)
      kw = dict(
          probe_total=probe["K0_total"].to_numpy(),
          probe_clean=probe["K0_clean"].to_numpy(),
          probe_sem=probe["S0_sem"].to_numpy(),
      )
    metrics = list(metrics)
    vals = {mname: [] for mname in metrics}
    for t in range(len(x1s)):
      pz = None
      if sample_pair_effects and uniq:
        zz = rng.standard_normal((2, len(uniq)))
        pz = (zz[0][key_idx], zz[1][key_idx])
      ms, mp = self._mixtures(d, x1s[t], x2s[t], pair_z=pz)
      met = pred.compose_metrics(ms, mp, k, mode=mode, **kw)
      for mname in metrics:
        vals[mname].append(met[mname])
    out = query[["model_id", "harness_id", "task_id"]].copy()
    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
    for mname in metrics:
      arr = np.stack(vals[mname])
      out[f"{mname}_mean"] = arr.mean(0)
      out[f"{mname}_lo"] = np.quantile(arr, lo_q, axis=0)
      out[f"{mname}_hi"] = np.quantile(arr, hi_q, axis=0)
    return out

  def _check_fitted(self):
    if not self.fitted:
      raise RuntimeError("Call fit() first.")
