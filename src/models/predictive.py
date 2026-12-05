"""Closed-form reliability predictors shared by Hurdle-BB-IRT and all baselines.

Every model in ``src/models`` reduces a query cell ``(m, h, i)`` to two
independent latent distributions:

* ``S`` -- the Stage-1 per-trial operational survival probability ``s``.
* ``P`` -- the Stage-2 per-trial semantic solve probability among survivors.

Each one is a finite mixture of components, where a component is either a
``Beta(a, b)`` law or a point mass ``p``. Mixtures cover:

* plug-in point predictions (one point mass),
* conjugate Beta predictions (one Beta),
* Gauss-Hermite integration over a Gaussian random effect (many components),
* posterior updates after a probe (re-weighted / conjugate-updated components).

For a trial ``Y = Z * W`` with ``Z | s ~ Bern(s)``, ``W | P ~ Bern(P)``,
``Z`` independent of ``W`` given ``(s, P)``, and ``s`` independent of ``P``:

* ``Pass^k_sem   = E[P^k]``
* ``Pass@k_sem   = 1 - E[(1 - P)^k]``
* ``Pass^k_raw   = E[s^k] E[P^k]``                    (the hurdle collapse law)
* ``Pass@k_raw   = 1 - E[(1 - s P)^k]``
                 ``= 1 - sum_j C(k, j) E[(1-s)^(k-j) s^j] E[(1-P)^j]``

The last identity writes ``1 - sP = (1 - s) + s (1 - P)``, so every term of
the sum is non-negative. This avoids the catastrophic cancellation of the
equivalent alternating expansion ``1 - sum_j C(k,j) (-s)^j E[P^j]``, which is
also exposed (``raw_pass_at_k_alternating``) for verification.

All arithmetic is float64 NumPy and log-space where it matters.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Sequence

import numpy as np
from scipy import special as sp

__all__ = [
    "Mixture",
    "beta_mixture",
    "point_mixture",
    "theoretical_rho_raw",
    "theoretical_rho_raw_pooled",
    "theoretical_raw_pass_pow_k",
    "theoretical_raw_pass_at_k",
    "beta_pass_pow_k",
    "beta_pass_at_k",
    "raw_pass_at_k_alternating",
    "compose_metrics",
    "gauss_hermite_normal",
]


# ---------------------------------------------------------------------------
# Elementary closed forms
# ---------------------------------------------------------------------------


def _log_beta(a, b):
  return sp.gammaln(a) + sp.gammaln(b) - sp.gammaln(a + b)


def beta_pass_pow_k(a, b, k):
  """``E[P^k]`` for ``P ~ Beta(a, b)``: ``B(a + k, b) / B(a, b)``."""
  a = np.asarray(a, dtype=np.float64)
  b = np.asarray(b, dtype=np.float64)
  return np.exp(_log_beta(a + k, b) - _log_beta(a, b))


def beta_pass_at_k(a, b, k):
  """``1 - E[(1 - P)^k]`` for ``P ~ Beta(a, b)``."""
  a = np.asarray(a, dtype=np.float64)
  b = np.asarray(b, dtype=np.float64)
  return -np.expm1(_log_beta(a, b + k) - _log_beta(a, b))


def theoretical_rho_raw(rho_sem, mu, s):
  """Raw intraclass correlation of ``Y = Z W``.

  ``rho_raw = rho_sem * s (1 - mu) / (1 - s mu)``.
  Derivation: ``Var(sP) / (s mu (1 - s mu)) = s^2 rho mu (1-mu) / (s mu (1-s mu))``.
  """
  rho_sem = np.asarray(rho_sem, dtype=np.float64)
  mu = np.asarray(mu, dtype=np.float64)
  s = np.asarray(s, dtype=np.float64)
  return rho_sem * s * (1.0 - mu) / (1.0 - s * mu)


def theoretical_rho_raw_pooled(rho_sem, mu, s, weights=None):
  """Benchmark-level raw ICC when cells (tasks) differ in ``s_i``, ``mu_i``, ``rho_i``.

  A random cell ``i`` (weight ``w_i``) has trials ``Y | i, P ~ iid Bern(s_i P)``,
  ``P | i ~ Beta`` with mean ``mu_i`` and ICC ``rho_i``. With
  ``m = sum_i w_i s_i mu_i``,

      rho_raw_pooled = [ sum_i w_i s_i^2 rho_i mu_i (1 - mu_i)      (within)
                         + Var_i(s_i mu_i) ] / (m (1 - m))            (between)

  The between-cell term is non-negative. It is why task-clustered aborts
  (``Var_i(s_i) > 0``) push the empirical benchmark-level ``rho_raw`` above the
  constant-``s`` curve ``theoretical_rho_raw``; that formula is exact only
  within a stratum of constant ``s`` (and ``mu``, ``rho``).
  """
  rho_sem = np.asarray(rho_sem, dtype=np.float64)
  mu = np.asarray(mu, dtype=np.float64)
  s = np.asarray(s, dtype=np.float64)
  w = np.ones_like(mu) if weights is None else np.asarray(weights, np.float64)
  w = w / w.sum()
  sm = s * mu
  m = float(np.sum(w * sm))
  within = float(np.sum(w * s**2 * rho_sem * mu * (1 - mu)))
  between = float(np.sum(w * sm**2) - m**2)
  return dict(rho_raw=(within + between) / (m * (1 - m)),
              within=within / (m * (1 - m)), between=between / (m * (1 - m)),
              mean_p1_raw=m)


def theoretical_raw_pass_pow_k(pass_pow_k_sem, s, k):
  """Raw all-k-succeed rate under a fixed survival ``s``: ``s^k Pass^k_sem``."""
  return np.asarray(s, dtype=np.float64) ** k * np.asarray(pass_pow_k_sem)


def theoretical_raw_pass_at_k(mu, rho_sem, s, k):
  """Raw ``Pass@k`` for ``P ~ Beta`` with mean ``mu``, ICC ``rho_sem``, point ``s``.

  Uses the numerically stable positive expansion. ``rho_sem`` in ``(0, 1)``.
  """
  phi = (1.0 - rho_sem) / rho_sem
  mix_p = beta_mixture(np.atleast_1d(mu * phi), np.atleast_1d((1 - mu) * phi))
  mix_s = point_mixture(np.atleast_1d(s))
  return compose_metrics(mix_s, mix_p, k)["pass_at_k_raw"]


def raw_pass_at_k_alternating(pass_pow_j_sem: Sequence[float], s: float, k: int):
  """Spec formula ``1 - sum_{j=0}^k C(k,j) (-s)^j Pass^j_sem`` (point ``s``).

  ``pass_pow_j_sem[j] = E[P^j]`` for ``j = 0..k`` (``pass_pow_j_sem[0] == 1``).
  Exact algebraically; prone to cancellation for large ``k`` (verification only).
  """
  tot = 0.0
  for j in range(k + 1):
    tot += math.comb(k, j) * (-s) ** j * pass_pow_j_sem[j]
  return 1.0 - tot


def gauss_hermite_normal(n: int = 20):
  """Nodes ``z`` and weights ``w`` with ``sum w f(z) ~= E[f(Z)]``, ``Z ~ N(0,1)``."""
  x, w = np.polynomial.hermite.hermgauss(n)
  return x * math.sqrt(2.0), w / math.sqrt(math.pi)


# ---------------------------------------------------------------------------
# Mixture distributions on [0, 1]
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class Mixture:
  """Batch of finite mixtures over ``[0, 1]``.

  Shapes are ``(n_cells, n_components)``. ``is_point[c, j]`` selects a point
  mass at ``p``; otherwise the component is ``Beta(a, b)``. Unused columns
  carry ``log_w = -inf``.
  """

  log_w: np.ndarray
  a: np.ndarray
  b: np.ndarray
  p: np.ndarray
  is_point: np.ndarray

  @property
  def n(self) -> int:
    return self.log_w.shape[0]

  def normalized(self) -> "Mixture":
    lse = sp.logsumexp(self.log_w, axis=1, keepdims=True)
    return dataclasses.replace(self, log_w=self.log_w - lse)

  def log_moment(self, j, l) -> np.ndarray:
    """``log E[X^j (1 - X)^l]`` per cell; ``j``, ``l`` broadcast per cell."""
    j = np.broadcast_to(np.asarray(j, dtype=np.float64), (self.n,))[:, None]
    l = np.broadcast_to(np.asarray(l, dtype=np.float64), (self.n,))[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
      a = np.where(self.is_point, 1.0, self.a)
      b = np.where(self.is_point, 1.0, self.b)
      lb = _log_beta(a + j, b + l) - _log_beta(a, b)
      p = np.clip(self.p, 0.0, 1.0)
      lp = np.where(j > 0, j * np.log(p), 0.0) + np.where(
          l > 0, l * np.log1p(-p), 0.0
      )
      comp = np.where(self.is_point, lp, lb)
      comp = np.where(np.isfinite(self.log_w), comp, -np.inf)
    return sp.logsumexp(self.log_w + comp, axis=1)

  def moment(self, j, l=0) -> np.ndarray:
    return np.exp(self.log_moment(j, l))

  def mean(self) -> np.ndarray:
    return self.moment(1, 0)

  def update(self, successes, trials) -> "Mixture":
    """Posterior after ``successes`` out of ``trials`` iid Bernoulli(X) draws.

    Beta components update conjugately; every component weight is multiplied
    by its marginal likelihood (Beta-Binomial or Binomial, without the common
    binomial coefficient).
    """
    s = np.broadcast_to(np.asarray(successes, dtype=np.float64), (self.n,))
    t = np.broadcast_to(np.asarray(trials, dtype=np.float64), (self.n,))
    f = t - s
    if np.any(s < 0) or np.any(f < 0):
      raise ValueError("Need 0 <= successes <= trials.")
    sc, fc = s[:, None], f[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
      a = np.where(self.is_point, 1.0, self.a)
      b = np.where(self.is_point, 1.0, self.b)
      lml_beta = _log_beta(a + sc, b + fc) - _log_beta(a, b)
      p = np.clip(self.p, 0.0, 1.0)
      lml_pt = np.where(sc > 0, sc * np.log(p), 0.0) + np.where(
          fc > 0, fc * np.log1p(-p), 0.0
      )
      lml = np.where(self.is_point, lml_pt, lml_beta)
      log_w = np.where(np.isfinite(self.log_w), self.log_w + lml, -np.inf)
    new = Mixture(
        log_w=log_w,
        a=np.where(self.is_point, self.a, self.a + sc),
        b=np.where(self.is_point, self.b, self.b + fc),
        p=self.p,
        is_point=self.is_point,
    )
    return new.normalized()


def beta_mixture(a, b, log_w=None) -> Mixture:
  """Mixture of Betas. ``a``, ``b``: ``(n,)`` or ``(n, c)``."""
  a = np.atleast_1d(np.asarray(a, dtype=np.float64))
  b = np.atleast_1d(np.asarray(b, dtype=np.float64))
  if a.ndim == 1:
    a, b = a[:, None], b[:, None]
  if log_w is None:
    log_w = np.full(a.shape, -math.log(a.shape[1]))
  return Mixture(
      log_w=np.asarray(log_w, dtype=np.float64),
      a=a,
      b=b,
      p=np.full(a.shape, 0.5),
      is_point=np.zeros(a.shape, dtype=bool),
  ).normalized()


def point_mixture(p, log_w=None) -> Mixture:
  """Mixture of point masses. ``p``: ``(n,)`` or ``(n, c)``."""
  p = np.atleast_1d(np.asarray(p, dtype=np.float64))
  if p.ndim == 1:
    p = p[:, None]
  if log_w is None:
    log_w = np.full(p.shape, -math.log(p.shape[1]))
  return Mixture(
      log_w=np.asarray(log_w, dtype=np.float64),
      a=np.ones(p.shape),
      b=np.ones(p.shape),
      p=p,
      is_point=np.ones(p.shape, dtype=bool),
  ).normalized()


# ---------------------------------------------------------------------------
# Composition into reliability metrics
# ---------------------------------------------------------------------------


def _fresh(mix_s: Mixture, mix_p: Mixture, k):
  """Fresh-run metrics for per-cell integer ``k >= 0`` arrays."""
  k = np.broadcast_to(np.asarray(k, dtype=np.int64), (mix_p.n,))
  kmax = int(k.max()) if k.size else 0
  pass_pow_sem = mix_p.moment(k, 0)
  pass_at_sem = -np.expm1(mix_p.log_moment(0, k))
  pass_pow_raw = mix_s.moment(k, 0) * pass_pow_sem
  # Stable positive expansion of E[(1 - sP)^k].
  fail_all_raw = np.zeros(mix_p.n)
  for j in range(kmax + 1):
    active = j <= k
    if not np.any(active):
      continue
    lc = sp.gammaln(k + 1.0) - sp.gammaln(j + 1.0) - sp.gammaln(
        np.maximum(k - j, 0) + 1.0
    )
    term = np.exp(
        lc + mix_s.log_moment(j, np.maximum(k - j, 0)) + mix_p.log_moment(0, j)
    )
    fail_all_raw += np.where(active, term, 0.0)
  pass_at_raw = 1.0 - fail_all_raw
  return dict(
      pass_pow_k_sem=pass_pow_sem,
      pass_at_k_sem=pass_at_sem,
      pass_pow_k_raw=pass_pow_raw,
      pass_at_k_raw=np.clip(pass_at_raw, 0.0, 1.0),
  )


def compose_metrics(
    mix_s: Mixture,
    mix_p: Mixture,
    k: int,
    probe_total=None,
    probe_clean=None,
    probe_sem=None,
    mode: str = "fresh",
) -> dict[str, np.ndarray]:
  """Pass^k, Pass@k, wedge (raw and semantic), with an optional probe.

  Args:
    mix_s: prior survival mixtures (one per cell).
    mix_p: prior semantic solve mixtures (one per cell).
    k: number of deployment runs.
    probe_total, probe_clean, probe_sem: per-cell probe counts ``K0_total``,
      ``K0_clean`` (Stage-1 survivors) and ``S0_sem`` (semantic successes among
      survivors). ``None`` means no probe (cold start).
    mode: ``"fresh"`` -- predict ``k`` new runs after the probe.
      ``"total"`` -- the ``k`` runs include the probe runs. For raw metrics the
      probe consumes ``K0_total`` of the ``k`` runs. For semantic metrics the
      probe consumes ``K0_clean`` of the ``k`` clean runs. Requires
      ``k >= K0_total``.

  Returns:
    Dict of ``(n,)`` arrays: ``pass_pow_k_{raw,sem}``, ``pass_at_k_{raw,sem}``,
    ``wedge_{raw,sem}`` (``Pass@k - Pass^k``), ``p1_{raw,sem}``, ``s_mean``,
    ``mu_mean``.
  """
  n = mix_p.n
  if probe_total is None:
    probe_total = np.zeros(n)
    probe_clean = np.zeros(n)
    probe_sem = np.zeros(n)
  k0t = np.broadcast_to(np.asarray(probe_total, dtype=np.int64), (n,))
  k0c = np.broadcast_to(np.asarray(probe_clean, dtype=np.int64), (n,))
  s0 = np.broadcast_to(np.asarray(probe_sem, dtype=np.int64), (n,))
  if np.any(k0c > k0t) or np.any(s0 > k0c) or np.any(s0 < 0):
    raise ValueError("Need 0 <= S0_sem <= K0_clean <= K0_total.")
  post_s = mix_s.update(k0c, k0t)
  post_p = mix_p.update(s0, k0c)
  out = {}
  if mode == "fresh":
    out.update(_fresh(post_s, post_p, np.full(n, k)))
  elif mode == "total":
    if np.any(k0t > k):
      raise ValueError("mode='total' needs k >= K0_total.")
    rem_raw = k - k0t
    rem_sem = k - k0c
    f_raw = _fresh(post_s, post_p, rem_raw)
    f_sem = _fresh(post_s, post_p, rem_sem)
    probe_all_raw = s0 == k0t  # every probe run survived and solved
    probe_any_raw = s0 >= 1
    probe_all_sem = s0 == k0c
    out["pass_pow_k_raw"] = np.where(probe_all_raw, f_raw["pass_pow_k_raw"], 0.0)
    out["pass_at_k_raw"] = np.where(probe_any_raw, 1.0, f_raw["pass_at_k_raw"])
    out["pass_pow_k_sem"] = np.where(probe_all_sem, f_sem["pass_pow_k_sem"], 0.0)
    out["pass_at_k_sem"] = np.where(probe_any_raw, 1.0, f_sem["pass_at_k_sem"])
  else:
    raise ValueError(f"Unknown mode {mode!r}")
  out["wedge_raw"] = out["pass_at_k_raw"] - out["pass_pow_k_raw"]
  out["wedge_sem"] = out["pass_at_k_sem"] - out["pass_pow_k_sem"]
  out["s_mean"] = post_s.mean()
  out["mu_mean"] = post_p.mean()
  out["p1_raw"] = out["s_mean"] * out["mu_mean"]
  out["p1_sem"] = out["mu_mean"]
  return out
