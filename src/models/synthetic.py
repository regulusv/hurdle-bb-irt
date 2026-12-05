"""Synthetic Hurdle-BB-IRT panels that mimic the Phase-1 sparse TB2 graph."""

from __future__ import annotations

import dataclasses
import math
import os

import numpy as np
import pandas as pd

from src.models import predictive as pred

DEFAULT_CELLS_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "data", "processed", "cells_tb2.parquet"
)


@dataclasses.dataclass
class SyntheticTruth:
  """True parameters (centered as in the model) and the generated cells."""

  cells: pd.DataFrame
  params: dict
  pairs: list
  heldout_pairs: list


def sparse_bipartite_pairs(n_models, n_harnesses, n_pairs, rng):
  """Connected bipartite edge set where every node has degree >= 2 if possible.

  Builds a random 2-regular-ish backbone (a cycle through all nodes) and adds
  random extra edges, giving a 2-core similar to the Phase-1 audit.
  """
  pairs = set()
  ms = list(rng.permutation(n_models))
  hs = list(rng.permutation(n_harnesses))
  # Alternate cycle m0-h0-m1-h1-...: covers all nodes, every degree >= 2.
  length = max(n_models, n_harnesses)
  for t in range(length):
    m = ms[t % n_models]
    h = hs[t % n_harnesses]
    m_next = ms[(t + 1) % n_models]
    pairs.add((m, h))
    pairs.add((m_next, h))
  while len(pairs) < n_pairs:
    pairs.add((int(rng.integers(n_models)), int(rng.integers(n_harnesses))))
  return sorted((int(a), int(b)) for a, b in pairs)


def load_phase1_pairs(path=DEFAULT_CELLS_PATH):
  """Real ``(model, harness)`` edges and task count from Phase 1, if present."""
  if not os.path.exists(path):
    return None
  df = pd.read_parquet(path)
  if "in_2core" in df.columns:
    df = df[df["in_2core"]]
  pairs = sorted(set(zip(df["model_id"], df["harness_id"])))
  return dict(
      pairs=pairs,
      n_tasks=df["task_id"].nunique(),
      k_total=int(df["K_total"].median()),
  )


def simulate_panel(
    n_models: int = 18,
    n_harnesses: int = 16,
    n_pairs: int = 48,
    n_tasks: int = 89,
    k_total: int = 5,
    seed: int = 0,
    sd: dict | None = None,
    surv_intercept: float = 3.0,
    rho_intercept: float = -1.0,
    pairs: list | None = None,
    n_heldout_pairs: int = 0,
    per_cell_k: bool = False,
    b_mean: float = 0.0,
    cells_template: pd.DataFrame | None = None,
) -> SyntheticTruth:
  """Draw parameters from the Hurdle-BB-IRT prior and simulate trial counts.

  Args:
    pairs: optional list of ``(model_label, harness_label)`` edges (for example
      the real Phase-1 2-core); overrides ``n_models``, ``n_harnesses``,
      ``n_pairs``.
    n_heldout_pairs: extra cold-start pairs (not in ``cells``) returned in
      ``heldout_pairs`` for out-of-sample checks.
    per_cell_k: draw ``K_total`` in ``{3, ..., k_total}`` per cell (sparse
      trial counts as in TB2 partial submissions).
    b_mean: mean of the task difficulties ``b_i``.
    cells_template: optional real cell frame (``model_id, harness_id,
      task_id, K_total``), e.g. the Phase-1 2-core. The simulation then uses
      exactly its pairs, tasks, cells and per-cell ``K_total`` (plasmode
      design); ``pairs``, ``n_tasks`` and ``k_total`` are ignored.
  """
  template_k = None
  if cells_template is not None:
    tpl = cells_template
    pairs = sorted(set(zip(tpl.model_id.astype(str), tpl.harness_id.astype(str))))
    task_names = sorted(tpl.task_id.astype(str).unique())
    n_tasks = len(task_names)
    template_k = {
        (str(a), str(b), str(c)): int(k)
        for a, b, c, k in zip(tpl.model_id, tpl.harness_id, tpl.task_id,
                              tpl.K_total)
    }
  rng = np.random.default_rng(seed)
  sd = dict(
      alpha=0.8, beta=0.8, gamma=0.8, u=0.4,
      theta=1.0, eta=0.7, nu=0.4, b=1.5, atilde=0.3,
      kappa=0.7, zeta=0.7, delta=0.6,
  ) | (sd or {})
  if pairs is not None:
    m_labels = sorted({str(a) for a, _ in pairs})
    h_labels = sorted({str(b) for _, b in pairs})
    m_of = {x: j for j, x in enumerate(m_labels)}
    h_of = {x: j for j, x in enumerate(h_labels)}
    edge_idx = sorted({(m_of[str(a)], h_of[str(b)]) for a, b in pairs})
    n_models, n_harnesses = len(m_labels), len(h_labels)
  else:
    m_labels = [f"m{j:02d}" for j in range(n_models)]
    h_labels = [f"h{j:02d}" for j in range(n_harnesses)]
    edge_idx = sparse_bipartite_pairs(n_models, n_harnesses, n_pairs, rng)
  t_labels = ([f"t{j:03d}" for j in range(n_tasks)] if template_k is None
              else task_names)

  def centered(n, s):
    x = rng.normal(0, s, n)
    return x - x.mean()

  theta = centered(n_models, sd["theta"])
  eta = centered(n_harnesses, sd["eta"])
  kappa = centered(n_models, sd["kappa"])
  zeta = centered(n_harnesses, sd["zeta"])
  alpha = centered(n_models, sd["alpha"])
  beta = centered(n_harnesses, sd["beta"])
  b = rng.normal(b_mean, sd["b"], n_tasks)
  atil = centered(n_tasks, sd["atilde"])
  a = np.exp(atil)
  gamma = rng.normal(0, sd["gamma"], n_tasks)
  delta = rng.normal(0, sd["delta"], n_tasks)

  existing = set(edge_idx)
  held = []
  while len(held) < n_heldout_pairs:
    cand = (int(rng.integers(n_models)), int(rng.integers(n_harnesses)))
    if cand not in existing and cand not in held:
      held.append(cand)
  all_pairs = edge_idx + held
  u = rng.normal(0, sd["u"], len(all_pairs))
  nu = rng.normal(0, sd["nu"], len(all_pairs))

  rows = []
  for pj, (m, h) in enumerate(all_pairs):
    for i in range(n_tasks):
      if template_k is not None and pj < len(edge_idx):
        kt_tpl = template_k.get((m_labels[m], h_labels[h], t_labels[i]))
        if kt_tpl is None or kt_tpl < 1:
          continue
      else:
        kt_tpl = None
      eta_s = surv_intercept + alpha[m] + beta[h] + gamma[i] + u[pj]
      s = 1 / (1 + math.exp(-eta_s))
      eta_mu = a[i] * (theta[m] + eta[h] + nu[pj] - b[i])
      mu = 1 / (1 + math.exp(-eta_mu))
      eta_rho = rho_intercept + kappa[m] + zeta[h] + delta[i]
      rho = 1 / (1 + math.exp(-eta_rho))
      phi = (1 - rho) / rho
      if kt_tpl is not None:
        kt = kt_tpl
      else:
        kt = int(rng.integers(3, k_total + 1)) if per_cell_k else k_total
      p_cell = rng.beta(mu * phi, (1 - mu) * phi) if phi > 0 else mu
      z = rng.random(kt) < s
      w = rng.random(kt) < p_cell
      kc = int(z.sum())
      ssem = int((z & w).sum())
      rows.append(dict(
          model_id=m_labels[m], harness_id=h_labels[h], task_id=t_labels[i],
          K_total=kt, K_clean=kc, S_raw=ssem, S_sem=ssem,
          true_s=s, true_mu=mu, true_rho=rho, true_p_cell=p_cell,
          heldout=pj >= len(edge_idx),
      ))
  df = pd.DataFrame(rows)
  phi = (1 - df["true_rho"]) / df["true_rho"]
  for k in (1, 5):
    df[f"true_pass_pow_{k}_sem"] = pred.beta_pass_pow_k(
        df["true_mu"] * phi, (1 - df["true_mu"]) * phi, k)
    df[f"true_pass_pow_{k}_raw"] = df["true_s"] ** k * df[f"true_pass_pow_{k}_sem"]
  df["true_pass_at_5_sem"] = pred.beta_pass_at_k(
      df["true_mu"] * phi, (1 - df["true_mu"]) * phi, 5)
  params = dict(
      theta=pd.Series(theta, index=m_labels),
      eta=pd.Series(eta, index=h_labels),
      b=pd.Series(b, index=t_labels),
      a=pd.Series(a, index=t_labels),
      kappa=pd.Series(kappa, index=m_labels),
      zeta=pd.Series(zeta, index=h_labels),
      delta=pd.Series(delta, index=t_labels),
      alpha=pd.Series(alpha, index=m_labels),
      beta=pd.Series(beta, index=h_labels),
      gamma=pd.Series(gamma, index=t_labels),
      sd=sd,
  )
  train = df[~df["heldout"]].drop(columns="heldout").reset_index(drop=True)
  held_df = df[df["heldout"]].drop(columns="heldout").reset_index(drop=True)
  params["heldout_cells"] = held_df
  return SyntheticTruth(
      cells=train,
      params=params,
      pairs=[(m_labels[m], h_labels[h]) for m, h in edge_idx],
      heldout_pairs=[(m_labels[m], h_labels[h]) for m, h in held],
  )
