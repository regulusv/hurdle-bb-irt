"""Post-hoc ablation of Hurdle-BB-IRT (exploratory; not pre-registered).

Usage (from the project root):

    OMP_NUM_THREADS=1 .venv_repro/bin/python -m src.eval.run_ablation \
        [--workers 16] [--n-draws 20] [--blocks lopo0,lopo2,temporal] [--quick]

Variants (every fit is fold-internal and uses ``HurdleConfig.fast()``, the
preset of the shipped holdouts):

  a  ``a_hurdle``           shipped Hurdle-BB-IRT (Binomial Stage 1).
  b  ``b_hurdle_bbstage1``  Hurdle with a Beta-Binomial Stage 1. One global
                            survival ICC ``rho_s`` is a free parameter of the
                            Stage-1 MAP fit, so it is learned on the training
                            fold only.
  c  ``c_bbirt_nohurdle``   one-stage BB-IRT: ``K_clean := K_total`` (an aborted
                            trial is a failed attempt) and ``s == 1``.
  d1 ``d1_bbirt_global_rho``  c with ``logit rho = rho_0`` (no kappa, zeta, delta).
  d2 ``d2_bbirt_no_kappa``    c without the per-model term ``kappa_m``.
  d3 ``d3_bbirt_kappa_only``  c without ``zeta_h`` and ``delta_i``.
  f  ``f_bbirt_1pl``        c with task discrimination fixed at ``a_i = 1`` (1PL
                            mean, Beta law kept). Extra row, LOPO only; stored
                            under ``extra_variants`` so the main tables stay
                            unchanged.
  e  ``e_hurdle_exogenous``   shipped Hurdle where Stage 1 counts only exogenous
                            aborts (infra / API / sandbox): ``Z = 0`` iff the trial
                            had an exogenous exception and ``reward != 1``.
                            Timeouts become failed attempts.
  ``GLMM``                  HierarchicalBinomialGLMM (reference baseline,
                            ``FAST_KWARGS``). LOPO predictions are reused from
                            the shipped ``holdout_predictions.parquet``.

Blocks: LOPO K0 = 0 and K0 = 2 (95 non-bridge 2-core pairs each) and the
temporal anchor split repeated over ``--n-draws`` anchor-task draws
("18-task calibration", draw 0 = the shipped split).

The model variants live in this file (``HurdleVariant``) so that
``src/models`` and the Phase-2 code hash stay unchanged. ``HurdleVariant()``
with default options reproduces ``HurdleBetaBinomialIRT`` bit for bit
(tests/test_ablation.py checks shipped LOPO folds).

Outputs (outputs/phase3/):
  posthoc_ablation.json              RMSE tables + paired two-way bootstraps
  posthoc_ablation_reliability.json  reliability-diagram data for a, b, c
  posthoc_ablation_meta.json         disclosure counts, rho_s, timings, checks
  posthoc_ablation_preds.parquet     every prediction (checkpointed)
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
  os.environ.setdefault(_v, "1")

import argparse
import dataclasses
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from src.eval import holdout_splits as hs  # noqa: E402
from src.models import predictive as pred  # noqa: E402
from src.models.hurdle_bb_irt import (  # noqa: E402
    STAGE1_GROUPS,
    STAGE2_GROUPS,
    HurdleBetaBinomialIRT,
    HurdleConfig,
    _Block,
    _Layout,
    beta_binomial_logpmf,
)

OUT = Path(os.environ.get("HBI_OUT_DIR", ROOT / "outputs" / "phase3"))
DATA = Path(os.environ.get("HBI_DATA_DIR", ROOT / "data" / "processed"))
SHIPPED = Path(os.environ.get("HBI_SHIPPED_PREDS",
                              ROOT / "outputs" / "phase3" / "holdout_predictions.parquet"))
SEED = 20261118
N_BOOT = 10000
K = hs.K_TARGET
FULL_RHO = ("kappa", "zeta", "delta")
TEMPORAL_LABEL = "temporal_18task_calibration"

METRICS = {
    "pass_pow_5": ("pass_pow_k_raw", "y_pass_pow_k"),
    "pass_at_5": ("pass_at_k_raw", "y_pass_at_k"),
    "wedge": ("wedge_raw", "y_wedge"),
    "pass_at_1": ("p1_raw", None),  # y_pass_at_1 (K0=0) or y_pass_at_1_rem (K0=2)
}


# ---------------------------------------------------------------------------
# Model variants
# ---------------------------------------------------------------------------


class HurdleVariant(HurdleBetaBinomialIRT):
  """Hurdle-BB-IRT with ablation switches (defaults = the shipped model).

  Args:
    stage1: ``"binomial"`` (shipped), ``"betabinomial"`` (global survival ICC
      ``rho_s``, ``logit rho_s ~ N(0, intercept_sd^2)``), or ``"none"``
      (one-stage BB-IRT: ``K_clean := K_total`` in fit and probe, ``s == 1``).
    rho_terms: subset of ``("kappa", "zeta", "delta")`` kept in
      ``logit rho = rho_0 + kappa_m + zeta_h + delta_i``.
  """

  def __init__(self, config: HurdleConfig | None = None, seed: int = 0,
               stage1: str = "binomial", rho_terms: Sequence[str] = FULL_RHO,
               fix_discrimination: bool = False):
    if stage1 not in ("binomial", "betabinomial", "none"):
      raise ValueError(stage1)
    rho_terms = tuple(t for t in FULL_RHO if t in set(rho_terms))
    config = config or HurdleConfig()
    if stage1 == "none":
      # Stage 1 sees only K_clean == K_total; do not let its trivial scales
      # drive the EB stopping rule.
      config = dataclasses.replace(
          config, eb_groups=tuple(g for g in config.eb_groups if g in STAGE2_GROUPS))
    super().__init__(config=config, seed=seed)
    self.stage1 = stage1
    self.rho_terms = rho_terms
    self.fix_discrimination = fix_discrimination

  @property
  def is_default(self) -> bool:
    return (self.stage1 == "binomial" and self.rho_terms == FULL_RHO
            and not self.fix_discrimination)

  # Layout -----------------------------------------------------------------
  def _build_index(self, df):
    super()._build_index(df)
    if self.is_default:
      return
    nm, nh, ni, npair = self.n_models, self.n_harnesses, self.n_tasks, self.n_pairs
    if self.stage1 == "betabinomial":
      self.layout1 = _Layout([
          _Block("c_s", 1, None),
          _Block("alpha", nm - 1, "alpha"),
          _Block("beta", nh - 1, "beta"),
          _Block("gamma", ni - 1, "gamma"),
          _Block("u", npair, "u"),
          _Block("lrho_s", 1, None),
      ])
    keep = set(self.rho_terms)
    self.layout2 = _Layout([
        _Block("theta", nm - 1, "theta"),
        _Block("eta", nh - 1, "eta"),
        _Block("nu", npair, "nu"),
        _Block("b0", 1, None),
        _Block("btilde", ni - 1, "btilde"),
        _Block("atilde", 0 if self.fix_discrimination else ni - 1, "atilde"),
        _Block("rho0", 1, None),
        _Block("kappa", nm - 1 if "kappa" in keep else 0, "kappa"),
        _Block("zeta", nh - 1 if "zeta" in keep else 0, "zeta"),
        _Block("delta", ni - 1 if "delta" in keep else 0, "delta"),
    ])

  def _full_effects(self, blk1=None, blk2=None):
    if self.is_default:
      return super()._full_effects(blk1, blk2)
    out = super()._full_effects(blk1, None) if blk1 is not None else {}
    if blk1 is not None and "lrho_s" in blk1:
      out["lrho_s"] = blk1["lrho_s"][0]
    if blk2 is not None:
      keep = set(self.rho_terms)
      zeros = lambda n: torch.zeros(n, dtype=blk2["theta"].dtype)
      out["theta"] = self._qm @ blk2["theta"]
      out["eta"] = self._qh @ blk2["eta"]
      out["nu"] = blk2["nu"]
      out["b"] = blk2["b0"][0] + self._qi @ blk2["btilde"]
      out["a"] = (torch.ones(self.n_tasks, dtype=blk2["theta"].dtype)
                  if self.fix_discrimination else torch.exp(self._qi @ blk2["atilde"]))
      out["rho0"] = blk2["rho0"][0]
      out["kappa"] = self._qm @ blk2["kappa"] if "kappa" in keep else zeros(self.n_models)
      out["zeta"] = self._qh @ blk2["zeta"] if "zeta" in keep else zeros(self.n_harnesses)
      out["delta"] = self._qi @ blk2["delta"] if "delta" in keep else zeros(self.n_tasks)
    return out

  # Objective ----------------------------------------------------------------
  def _neg_log_post1(self, vec, d, sig):
    if self.stage1 != "betabinomial":
      return super()._neg_log_post1(vec, d, sig)
    blk = self.layout1.unpack(vec)
    eff = self._full_effects(blk1=blk)
    eta_s = self._eta_s(eff, d)
    ll = beta_binomial_logpmf(d.k_clean, d.k_total, eta_s,
                              eff["lrho_s"] * torch.ones_like(eta_s)).sum()
    return -ll + self._neg_log_prior(blk, self.layout1, sig)

  def fit(self, cells: pd.DataFrame, verbose: bool = False):
    if self.stage1 == "none":
      cells = cells.copy()
      cells["K_clean"] = cells["K_total"]
    return super().fit(cells, verbose=verbose)

  @property
  def rho_s(self) -> float:
    if self.stage1 != "betabinomial":
      return float("nan")
    return float(torch.sigmoid(self.layout1.unpack(self.x1)["lrho_s"][0]))

  # Prediction -----------------------------------------------------------------
  def _mixtures(self, d, x1=None, x2=None, integrate_pair_effect=True, pair_z=None):
    ms, mp = super()._mixtures(d, x1, x2, integrate_pair_effect, pair_z)
    if self.stage1 == "none":
      ms = pred.point_mixture(np.ones(mp.n))
    elif self.stage1 == "betabinomial":
      x1 = self.x1 if x1 is None else x1
      rs = float(torch.sigmoid(self.layout1.unpack(x1)["lrho_s"][0]))
      phi = (1.0 - rs) / rs
      # Point nodes s (sigmoid of finite logits) -> Beta(s phi, (1 - s) phi).
      # The clip only guards float64 rounding of s to exactly 0 or 1.
      p = np.clip(ms.p, 1e-15, 1.0 - 1e-15)
      ms = pred.beta_mixture(p * phi, (1.0 - p) * phi, log_w=ms.log_w)
    return ms, mp

  def predict(self, query, k, probe=None, mode="fresh", integrate_pair_effect=True):
    if self.stage1 == "none" and probe is not None:
      probe = probe.copy()
      probe["K0_clean"] = probe["K0_total"]
    out = super().predict(query, k, probe=probe, mode=mode,
                          integrate_pair_effect=integrate_pair_effect)
    d = self._query_data(query.reset_index(drop=True))
    ms, _ = self._mixtures(d, integrate_pair_effect=integrate_pair_effect)
    if probe is None:
      p_all = ms.moment(k)
    else:
      pr = probe.reset_index(drop=True)
      k0t = pr["K0_total"].to_numpy(np.int64)
      k0c = pr["K0_clean"].to_numpy(np.int64)
      post = ms.update(k0c, k0t)
      if mode == "fresh":
        p_all = post.moment(k)
      else:
        p_all = np.where(k0c == k0t, post.moment(np.maximum(k - k0t, 0)), 0.0)
    out["p_all_survive_k"] = p_all
    out["rho_s"] = self.rho_s
    return out


VARIANTS: Dict[str, Dict] = {
    "a_hurdle": dict(stage1="binomial", rho_terms=FULL_RHO, data="std"),
    "b_hurdle_bbstage1": dict(stage1="betabinomial", rho_terms=FULL_RHO, data="std"),
    "c_bbirt_nohurdle": dict(stage1="none", rho_terms=FULL_RHO, data="std"),
    "d1_bbirt_global_rho": dict(stage1="none", rho_terms=(), data="std"),
    "d2_bbirt_no_kappa": dict(stage1="none", rho_terms=("zeta", "delta"), data="std"),
    "d3_bbirt_kappa_only": dict(stage1="none", rho_terms=("kappa",), data="std"),
    "e_hurdle_exogenous": dict(stage1="binomial", rho_terms=FULL_RHO, data="exo"),
    "GLMM": dict(baseline="HierarchicalBinomialGLMM", data="std"),
    "f_bbirt_1pl": dict(stage1="none", rho_terms=FULL_RHO, fix_discrimination=True,
                        data="std"),
}
EXTRA_VARIANTS = ("f_bbirt_1pl",)
MAIN_VARIANTS = tuple(v for v in VARIANTS if v not in EXTRA_VARIANTS)
SHIPPED_NAME = {"a_hurdle": "HurdleBBIRT", "GLMM": "HierarchicalBinomialGLMM"}
REFERENCES = ("a_hurdle", "GLMM", "c_bbirt_nohurdle")  # c isolates the dispersion terms (d1-d3)


def make_model(variant: str):
  spec = VARIANTS[variant]
  if "baseline" in spec:
    from src.models import baselines as bl
    name = spec["baseline"]
    return bl.BASELINES[name](**dict(bl.FAST_KWARGS.get(name, {})))
  return HurdleVariant(config=HurdleConfig.fast(), stage1=spec["stage1"],
                       rho_terms=spec["rho_terms"],
                       fix_discrimination=spec.get("fix_discrimination", False))


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def load_panel():
  """2-core cells, canonical trials, targets, plus the exogenous-only versions."""
  cells_all = pd.read_parquet(DATA / "cells_tb2.parquet")
  cells = cells_all[cells_all["in_2core"].astype(bool)].reset_index(drop=True)
  trials = hs.select_canonical_trials(pd.read_parquet(DATA / "trials_tb2.parquet"), cells)
  targets = hs.build_target_cells(trials, k=K, k0=2)
  cells_exo = cells.copy()
  cells_exo["K_clean"] = cells_exo["K_total"] - cells_exo["n_exogenous_aborts"]
  # Probe survivors under the exogenous-only rule, from the first 2 trials.
  t = trials.sort_values(hs.KEYS + ["trial_idx"]).copy()
  t["_rank"] = t.groupby(hs.KEYS).cumcount()
  t["_z_exo"] = 1 - ((t["Z_survive"].astype(int) == 0)
                     & t["exc_is_exogenous"].astype(bool)).astype(int)
  pr = t[t["_rank"] < 2].groupby(hs.KEYS)["_z_exo"].sum().rename("K0_clean_exo")
  targets_exo = targets.merge(pr.reset_index(), on=hs.KEYS, how="left")
  targets_exo["K0_clean"] = targets_exo.pop("K0_clean_exo").astype(int)
  return cells, trials, targets, cells_exo, targets_exo


def build_folds(cells, targets, blocks, n_draws, quick=False):
  out = []
  if "lopo0" in blocks or "lopo2" in blocks:
    k0s = tuple(k for k, b in ((0, "lopo0"), (2, "lopo2")) if b in blocks)
    lf = list(hs.lopo_folds(cells, targets, k0_values=k0s))
    if quick:
      keep = sorted({f.name.rsplit("|k0=", 1)[0] for f in lf})[:3]
      lf = [f for f in lf if f.name.rsplit("|k0=", 1)[0] in keep]
    out += lf
  metas = []
  if "temporal" in blocks:
    tf, metas = hs.temporal_anchor_folds_multi(cells, targets, n_draws=n_draws)
    out += tf
  for f in out:
    hs.assert_no_leakage(f)
  return out, metas


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------


def _worker(args):
  fold_name, protocol, k0, variant, train, query = args
  torch.set_num_threads(1)
  try:
    torch.set_num_interop_threads(1)
  except RuntimeError:
    pass
  t0 = time.time()
  model = make_model(variant)
  model.fit(train)
  q = query[hs.KEYS].reset_index(drop=True)
  if k0 == 0:
    p = model.predict(q, k=K)
  else:
    probe = query[["K0_total", "K0_clean", "S0_sem"]].reset_index(drop=True)
    p = model.predict(q, k=K, probe=probe, mode="total")
  keep = [c for c in ("pass_pow_k_raw", "pass_at_k_raw", "wedge_raw", "p1_raw",
                      "pass_pow_k_sem", "s_mean", "mu_mean", "rho_sem",
                      "p_all_survive_k", "rho_s") if c in p.columns]
  out = p[hs.KEYS + keep].copy()
  out["fold"] = fold_name
  out["protocol"] = protocol
  out["k0"] = k0
  out["variant"] = variant
  out["fit_seconds"] = time.time() - t0
  if hasattr(model, "sigma") and isinstance(getattr(model, "sigma", None), dict):
    out["sigma_kappa"] = model.sigma.get("kappa", np.nan)
    out["sigma_zeta"] = model.sigma.get("zeta", np.nan)
    out["sigma_delta"] = model.sigma.get("delta", np.nan)
  return out


def _draw_of(fold_name: str) -> int:
  return int(fold_name.split("|draw=")[1]) if "|draw=" in fold_name else -1


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

_W_CACHE: Dict = {}


def _weights(c1, c2, n_boot, seed):
  _, inv1 = np.unique(np.asarray(c1), return_inverse=True)
  _, inv2 = np.unique(np.asarray(c2), return_inverse=True)
  key = (inv1.tobytes(), inv2.tobytes(), n_boot, seed)
  if key not in _W_CACHE:
    n1, n2 = inv1.max() + 1, inv2.max() + 1
    rng = np.random.default_rng(seed)
    d1 = rng.integers(0, n1, size=(n_boot, n1))
    d2 = rng.integers(0, n2, size=(n_boot, n2))
    w1 = np.stack([np.bincount(d, minlength=n1) for d in d1]).astype(float)
    w2 = np.stack([np.bincount(d, minlength=n2) for d in d2]).astype(float)
    _W_CACHE.clear()
    _W_CACHE[key] = (inv1, inv2, w1, w2)
  return _W_CACHE[key]


def twoway_paired_bootstrap(pred_a, pred_b, target, task, pair, n_boot=N_BOOT, seed=SEED):
  """Paired two-way (task x pair) bootstrap of RMSE(a) - RMSE(b).

  Same draws as ``metrics.paired_twoway_bootstrap_rmse`` (Owen 2007 pigeonhole
  weights, rows then columns from one seeded generator). Returns the point
  difference, a 95% percentile CI, the two-sided p-value
  ``min(1, 2 min(P*(d >= 0), P*(d <= 0)))`` and the one-sided p for
  "a is better".
  """
  pa, pb, y = (np.asarray(x, float) for x in (pred_a, pred_b, target))
  inv1, inv2, w1, w2 = _weights(task, pair, n_boot, seed)

  def tot(v):
    mat = np.zeros((w1.shape[1], w2.shape[1]))
    np.add.at(mat, (inv1, inv2), v)
    return ((w1 @ mat) * w2).sum(axis=1)

  cnt = tot(np.ones_like(y))
  cnt = np.where(cnt > 0, cnt, np.nan)
  ra = np.sqrt(tot((pa - y) ** 2) / cnt)
  rb = np.sqrt(tot((pb - y) ** 2) / cnt)
  dd = ra - rb
  dd = dd[np.isfinite(dd)]
  n = len(dd)
  p_ge = (1 + np.sum(dd >= 0)) / (1 + n)
  p_le = (1 + np.sum(dd <= 0)) / (1 + n)
  ea = float(np.sqrt(np.mean((pa - y) ** 2)))
  eb = float(np.sqrt(np.mean((pb - y) ** 2)))
  return dict(rmse_a=ea, rmse_b=eb, diff=ea - eb,
              ci_low=float(np.quantile(dd, 0.025)), ci_high=float(np.quantile(dd, 0.975)),
              p_two_sided=float(min(1.0, 2 * min(p_ge, p_le))),
              p_one_sided_a_better=float(p_ge), n_boot=int(n))


def _aligned(preds: pd.DataFrame, targets: pd.DataFrame, fold_filter, variants):
  """Per-variant prediction arrays aligned on the reference cell order."""
  g = preds[fold_filter(preds)]
  ref = g[g.variant == "a_hurdle"][hs.KEYS + ["fold"]].sort_values(["fold"] + hs.KEYS)
  ref = ref.reset_index(drop=True)
  tgt = ref.merge(targets, on=hs.KEYS, how="left")
  arrs = {}
  for v in variants:
    pm = ref.merge(g[g.variant == v], on=hs.KEYS + ["fold"], how="left")
    if pm["pass_pow_k_raw"].isna().any():
      continue
    arrs[v] = pm
  return ref, tgt, arrs


def _target(tgt, metric, k0):
  if metric == "pass_at_1":
    return tgt["y_pass_at_1" if k0 == 0 else "y_pass_at_1_rem"].to_numpy(float)
  return tgt[METRICS[metric][1]].to_numpy(float)


def block_table(preds, targets, fold_filter, k0, variants, n_boot=N_BOOT):
  ref, tgt, arrs = _aligned(preds, targets, fold_filter, variants)
  task = tgt["task_id"].to_numpy()
  pair = (tgt["model_id"] + "|" + tgt["harness_id"]).to_numpy()
  model = tgt["model_id"].to_numpy()
  rmse, boot, boot_tm = {}, {}, {}
  for v, pm in arrs.items():
    rmse[v] = {}
    for m, (col, _) in METRICS.items():
      y = _target(tgt, m, k0)
      rmse[v][m] = float(np.sqrt(np.mean((pm[col].to_numpy(float) - y) ** 2)))
  for refv in REFERENCES:
    if refv not in arrs:
      continue
    boot[refv], boot_tm[refv] = {}, {}
    for v in arrs:
      if v == refv:
        continue
      boot[refv][v], boot_tm[refv][v] = {}, {}
      for m, (col, _) in METRICS.items():
        y = _target(tgt, m, k0)
        a = arrs[v][col].to_numpy(float)
        b = arrs[refv][col].to_numpy(float)
        boot[refv][v][m] = twoway_paired_bootstrap(a, b, y, task, pair, n_boot=n_boot)
        r = twoway_paired_bootstrap(a, b, y, task, model, n_boot=n_boot)
        boot_tm[refv][v][m] = {k: r[k] for k in ("diff", "ci_low", "ci_high", "p_two_sided")}
  mean_pred = {v: {"pass_pow_5": float(pm["pass_pow_k_raw"].mean()),
                   "p_all_survive_5": float(pm["p_all_survive_k"].mean())
                   if "p_all_survive_k" in pm and pm["p_all_survive_k"].notna().all() else None}
               for v, pm in arrs.items()}
  # RMSE split by whether every one of the 5 target trials completed (Z = 1).
  strata = {"all_5_completed": (tgt["K5_clean"] == K).to_numpy(),
            "some_noncompletion": (tgt["K5_clean"] < K).to_numpy()}
  by_stratum = {}
  for sname, mask in strata.items():
    by_stratum[sname] = {"n_cells": int(mask.sum())}
    for v, pm in arrs.items():
      by_stratum[sname][v] = {}
      for m, (col, _) in METRICS.items():
        y = _target(tgt, m, k0)[mask]
        p = pm[col].to_numpy(float)[mask]
        by_stratum[sname][v][m] = float(np.sqrt(np.mean((p - y) ** 2))) if mask.any() else None
      by_stratum[sname][v]["mean_pred_pass_pow_5"] = float(pm["pass_pow_k_raw"].to_numpy(float)[mask].mean())
    by_stratum[sname]["observed_mean_pass_pow_5"] = float(tgt["y_pass_pow_k"].to_numpy(float)[mask].mean())
  meta = dict(n_cells=len(ref), n_pairs=int(len(set(pair))), n_tasks=int(len(set(task))),
              n_folds=int(ref["fold"].nunique()),
              observed_mean_pass_pow_5=float(tgt["y_pass_pow_k"].mean()),
              observed_frac_all_5_survive=float((tgt["K5_clean"] == K).mean()))
  return dict(rmse=rmse, vs_reference_task_x_pair=boot,
              vs_reference_task_x_model=boot_tm, mean_prediction=mean_pred,
              rmse_by_completion_stratum=by_stratum, meta=meta)


def reliability(preds, targets, fold_filter, variants, n_bins=10):
  g = preds[fold_filter(preds)]
  out = {}
  for v in variants:
    pm = g[g.variant == v].merge(targets, on=hs.KEYS, how="left")
    if pm.empty:
      continue
    res = {}
    for name, pcol, y in (
        ("pass_pow_5_raw", "pass_pow_k_raw", pm["y_pass_pow_k"].to_numpy(float)),
        ("p_all_5_survive", "p_all_survive_k", (pm["K5_clean"] == K).to_numpy(float)),
    ):
      if pcol not in pm or pm[pcol].isna().any():
        continue
      p = pm[pcol].to_numpy(float)
      b = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
      bins = []
      for j in range(n_bins):
        sel = b == j
        bins.append(dict(lo=j / n_bins, hi=(j + 1) / n_bins, n=int(sel.sum()),
                         mean_pred=float(p[sel].mean()) if sel.any() else None,
                         mean_obs=float(y[sel].mean()) if sel.any() else None))
      ece = float(sum(x["n"] * abs(x["mean_pred"] - x["mean_obs"]) for x in bins if x["n"])
                  / len(p))
      res[name] = dict(bins=bins, mean_pred=float(p.mean()), mean_obs=float(y.mean()),
                       brier=float(np.mean((p - y) ** 2)), ece=ece, n=int(len(p)))
    out[v] = res
  return out


# ---------------------------------------------------------------------------
# Meta / disclosure counts
# ---------------------------------------------------------------------------


def disclosure_counts(trials_all: pd.DataFrame, cells: pd.DataFrame, trials: pd.DataFrame):
  prim = trials_all[trials_all["is_primary_run"].astype(bool)]
  ben = prim[prim["benign_exception"].astype(bool)]
  by = ben.groupby(["source", "exc_type_any"]).size()
  t = trials
  exo_trials = int(((t["Z_survive"] == 0) & t["exc_is_exogenous"].astype(bool)).sum())
  per_cell = (t.assign(_e=((t["Z_survive"] == 0) & t["exc_is_exogenous"].astype(bool)).astype(int))
              .groupby(hs.KEYS)["_e"].sum())
  chk = cells.set_index(hs.KEYS)["n_exogenous_aborts"].reindex(per_cell.index)
  return dict(
      benign_exception_rule=("A trial with an exception and reward == 1 keeps Z = 1, Y = 1 "
                             "(benign exception). Z = 0 iff exception AND reward != 1."),
      exogenous_only_rule=("Variant e: Z = 0 iff the trial had an exogenous exception "
                           "(exc_is_exogenous) AND reward != 1; every other abort counts "
                           "as a failed attempt (Z = 1, W = 0)."),
      n_primary_trials=int(len(prim)),
      n_benign_exceptions_primary=int(len(ben)),
      benign_by_source_and_type={f"{s}|{e}": int(n) for (s, e), n in by.items()},
      benign_by_source={k: int(v) for k, v in ben.groupby("source").size().items()},
      n_2core_cells=int(len(cells)),
      n_2core_aborts=int((cells["K_total"] - cells["K_clean"]).sum()),
      n_2core_exogenous_aborts_cells=int(cells["n_exogenous_aborts"].sum()),
      n_canonical_trials=int(len(t)),
      n_canonical_exogenous_aborts=exo_trials,
      exo_cell_counts_match_trials=bool((chk.fillna(-1).to_numpy() == per_cell.to_numpy()).all()),
  )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _json(path: Path, obj) -> None:
  def default(o):
    if isinstance(o, (np.integer,)):
      return int(o)
    if isinstance(o, (np.floating,)):
      return float(o)
    if isinstance(o, (np.bool_,)):
      return bool(o)
    if isinstance(o, np.ndarray):
      return o.tolist()
    raise TypeError(type(o))
  path.write_text(json.dumps(obj, indent=2, default=default) + "\n")


def shipped_reuse(shipped: pd.DataFrame, folds_names: set) -> pd.DataFrame:
  """Shipped GLMM LOPO predictions in the ablation schema."""
  g = shipped[(shipped.protocol == "lopo") & (shipped.model == SHIPPED_NAME["GLMM"])].copy()
  g = g[g.fold.isin(folds_names)]
  g["variant"] = "GLMM"
  return g[hs.KEYS + ["pass_pow_k_raw", "pass_at_k_raw", "wedge_raw", "p1_raw",
                      "fold", "protocol", "k0", "variant", "fit_seconds"]]


def run(workers: int, n_draws: int, blocks: Sequence[str], quick: bool, variants: Sequence[str]):
  OUT.mkdir(parents=True, exist_ok=True)
  cells, trials, targets, cells_exo, targets_exo = load_panel()
  folds, tmetas = build_folds(cells, targets, blocks, n_draws, quick)
  folds_exo, _ = build_folds(cells_exo, targets_exo, blocks, n_draws, quick)
  by_name_exo = {f.name: f for f in folds_exo}
  shipped = pd.read_parquet(SHIPPED)
  ckpt = OUT / ("posthoc_ablation_preds_quick.parquet" if quick else "posthoc_ablation_preds.parquet")
  done = pd.read_parquet(ckpt) if ckpt.exists() else pd.DataFrame(columns=["fold", "variant"])
  done_keys = set(zip(done["fold"], done["variant"]))
  jobs = []
  for f in folds:
    for v in variants:
      if (f.name, v) in done_keys:
        continue
      if v == "GLMM" and f.protocol == "lopo":
        continue  # reused from the shipped run
      ff = by_name_exo[f.name] if VARIANTS[v]["data"] == "exo" else f
      jobs.append((ff.name, ff.protocol, ff.k0, v, ff.train, ff.query))
  # Longest jobs first keeps the pool busy at the end.
  order = {"GLMM": 0, "b_hurdle_bbstage1": 1, "a_hurdle": 2, "e_hurdle_exogenous": 3}
  jobs.sort(key=lambda j: (0 if j[1] == "lopo" and j[2] == 0 else 1 if j[1] == "lopo" else 2,
                           order.get(j[3], 9)))
  print(f"[ablation] {len(folds)} folds, {len(jobs)} new fits on {workers} workers", flush=True)
  res = [done] if len(done) else []
  t0 = time.time()
  import concurrent.futures as cf
  import multiprocessing as mp
  if jobs:
    with cf.ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                max_tasks_per_child=10) as ex:
      futs = [ex.submit(_worker, j) for j in jobs]
      new = []
      for j, fut in enumerate(cf.as_completed(futs)):
        new.append(fut.result())
        if (j + 1) % 25 == 0 or j + 1 == len(futs):
          pd.concat(res + new, ignore_index=True).to_parquet(ckpt, index=False)
          print(f"[ablation]   {j + 1}/{len(futs)} fits ({time.time() - t0:.0f}s)", flush=True)
      res += new
  preds = pd.concat(res, ignore_index=True)
  names = {f.name for f in folds}
  if "GLMM" in variants:
    preds = pd.concat([preds, shipped_reuse(shipped, names)], ignore_index=True)
    preds = preds.drop_duplicates(subset=hs.KEYS + ["fold", "variant"], keep="first")
  preds = preds[preds.fold.isin(names)].reset_index(drop=True)
  if not quick:
    preds.to_parquet(ckpt, index=False)
  return analyze(preds, cells, trials, targets, targets_exo, shipped, tmetas, quick, variants)


def extra_variant_tables(preds, targets) -> Dict:
  """LOPO tables for extra variants vs a, c and GLMM (key ``extra_variants``)."""
  out = {}
  for v in EXTRA_VARIANTS:
    if not (preds.variant == v).any():
      continue
    out[v] = {"variants_compared": ["a_hurdle", "c_bbirt_nohurdle", "GLMM", v]}
    for k0 in (0, 2):
      filt = (lambda p, k0=k0: (p.protocol == "lopo") & (p.k0 == k0))
      if (filt(preds) & (preds.variant == v)).any():
        out[v][f"lopo_k0={k0}"] = block_table(
            preds, targets, filt, k0, ("a_hurdle", "c_bbirt_nohurdle", "GLMM", v))
  return out


def analyze(preds, cells, trials, targets, targets_exo, shipped, tmetas, quick, variants):
  variants = tuple(v for v in variants if v not in EXTRA_VARIANTS)
  extra = extra_variant_tables(preds, targets)
  preds = preds[~preds.variant.isin(EXTRA_VARIANTS)]
  tables: Dict = {
      "label": "POST HOC / EXPLORATORY ablation (not pre-registered)",
      "bootstrap": f"paired two-way task x pair cluster bootstrap, {N_BOOT}x, seed {SEED}; "
                   "two-sided p = min(1, 2 min tail); task x model clustering as sensitivity",
      "variants": {v: {k: (list(x) if isinstance(x, tuple) else x)
                       for k, x in VARIANTS[v].items()} for v in variants},
      "blocks": {},
  }
  rel = {"label": tables["label"], "blocks": {}}
  for k0 in (0, 2):
    filt = (lambda p, k0=k0: (p.protocol == "lopo") & (p.k0 == k0))
    if not filt(preds).any():
      continue
    key = f"lopo_k0={k0}"
    tables["blocks"][key] = block_table(preds, targets, filt, k0, variants)
    rel["blocks"][key] = reliability(preds, targets, filt,
                                     ("a_hurdle", "b_hurdle_bbstage1", "c_bbirt_nohurdle"))
  tp = preds[preds.protocol == "temporal_anchor"]
  if len(tp):
    for k0 in (0, 2):
      draws = sorted({_draw_of(f) for f in tp[tp.k0 == k0].fold})
      per_draw = {}
      for d in draws:
        filt = (lambda p, d=d, k0=k0: (p.protocol == "temporal_anchor") & (p.k0 == k0)
                & (p.fold.map(_draw_of) == d))
        per_draw[d] = block_table(preds, targets, filt, k0, variants)
      tables["blocks"][f"{TEMPORAL_LABEL}_k0={k0}"] = summarize_draws(per_draw)
  meta = {
      "label": tables["label"],
      "disclosure": disclosure_counts(pd.read_parquet(DATA / "trials_tb2.parquet"), cells, trials),
      "temporal_label": TEMPORAL_LABEL,
      "temporal_note": ("Temporal anchor split = 18-task calibration of each newer pair "
                        "(the anchors fit u_mh and nu_mh); it is not a cold start. "
                        f"{len(tmetas)} anchor-task draws, seeds {SEED}..{SEED + max(len(tmetas) - 1, 0)}; "
                        "draw 0 = the shipped split."),
      "temporal_draws": [{k: m[k] for k in ("draw", "seed", "n_test_pairs", "n_train_pairs",
                                             "n_anchor_tasks")} for m in tmetas],
      "fit_seconds_median": preds.groupby("variant")["fit_seconds"].median().to_dict(),
      "n_predictions": int(len(preds)),
  }
  b = preds[preds.variant == "b_hurdle_bbstage1"]
  if len(b):
    rs = b.groupby("fold")["rho_s"].first()
    meta["rho_s_bbstage1"] = dict(mean=float(rs.mean()), min=float(rs.min()),
                                  max=float(rs.max()), n_folds=int(len(rs)))
  for v in ("c_bbirt_nohurdle", "a_hurdle"):
    sv = preds[preds.variant == v]
    if len(sv) and "sigma_kappa" in sv:
      fs = sv.groupby("fold")[["sigma_kappa", "sigma_zeta", "sigma_delta"]].first()
      meta[f"sigma_rho_terms_{v}"] = fs.median().to_dict()
  meta["reproduces_shipped_a_hurdle"] = shipped_check(preds, shipped)
  if extra:
    tables["extra_variants"] = extra
  sfx = "_quick" if quick else ""
  _json(OUT / f"posthoc_ablation{sfx}.json", tables)
  _json(OUT / f"posthoc_ablation_reliability{sfx}.json", rel)
  _json(OUT / f"posthoc_ablation_meta{sfx}.json", meta)
  return tables, rel, meta


def summarize_draws(per_draw: Dict[int, Dict]) -> Dict:
  draws = sorted(per_draw)
  first = per_draw[draws[0]]
  variants = list(first["rmse"])
  out = {"n_draws": len(draws), "draws": draws, "rmse_mean": {}, "rmse_sd": {},
         "rmse_min": {}, "rmse_max": {}, "vs_reference": {}, "per_draw": per_draw}
  for v in variants:
    for stat, fn in (("rmse_mean", np.mean), ("rmse_sd", lambda x: np.std(x, ddof=1)),
                     ("rmse_min", np.min), ("rmse_max", np.max)):
      out[stat][v] = {m: float(fn([per_draw[d]["rmse"][v][m] for d in draws
                                   if v in per_draw[d]["rmse"]])) for m in METRICS}
  for refv in REFERENCES:
    out["vs_reference"][refv] = {}
    for v in variants:
      if v == refv:
        continue
      out["vs_reference"][refv][v] = {}
      for m in METRICS:
        rows = [per_draw[d]["vs_reference_task_x_pair"].get(refv, {}).get(v, {}).get(m)
                for d in draws]
        rows = [r for r in rows if r]
        if not rows:
          continue
        diffs = np.array([r["diff"] for r in rows])
        ps = np.array([r["p_two_sided"] for r in rows])
        out["vs_reference"][refv][v][m] = dict(
            diff_mean=float(diffs.mean()), diff_sd=float(diffs.std(ddof=1)) if len(diffs) > 1 else 0.0,
            frac_draws_variant_better=float(np.mean(diffs < 0)),
            frac_draws_p2_lt_0_05_variant_better=float(np.mean((ps < 0.05) & (diffs < 0))),
            frac_draws_p2_lt_0_05_variant_worse=float(np.mean((ps < 0.05) & (diffs > 0))),
            median_p_two_sided=float(np.median(ps)))
  return out


def shipped_check(preds, shipped) -> Dict:
  """Max |diff| between a_hurdle and the shipped HurdleBBIRT on common cells."""
  a = preds[preds.variant == "a_hurdle"]
  s = shipped[shipped.model == SHIPPED_NAME["a_hurdle"]].copy()
  s["fold"] = np.where(s.protocol == "temporal_anchor", s.fold + "|draw=0", s.fold)
  m = a.merge(s, on=hs.KEYS + ["fold"], suffixes=("", "_shipped"))
  res = {"n_cells_compared": int(len(m)),
         "n_folds_compared": int(m["fold"].nunique()) if len(m) else 0}
  for c in ("pass_pow_k_raw", "pass_at_k_raw", "wedge_raw", "p1_raw"):
    res[f"max_abs_diff_{c}"] = float(np.max(np.abs(m[c] - m[f"{c}_shipped"]))) if len(m) else None
  res["bit_identical"] = bool(len(m) and all(
      (m[c].to_numpy() == m[f"{c}_shipped"].to_numpy()).all()
      for c in ("pass_pow_k_raw", "pass_at_k_raw", "wedge_raw", "p1_raw")))
  return res


def run_extra(workers: int):
  cells, trials, targets, _, _ = load_panel()
  folds, _ = build_folds(cells, targets, ("lopo0", "lopo2"), 0)
  ckpt = OUT / "posthoc_ablation_preds.parquet"
  done = pd.read_parquet(ckpt)
  have = set(zip(done["fold"], done["variant"]))
  jobs = [(f.name, f.protocol, f.k0, v, f.train, f.query)
          for f in folds for v in EXTRA_VARIANTS if (f.name, v) not in have]
  print(f"[ablation-extra] {len(jobs)} new fits on {workers} workers", flush=True)
  import concurrent.futures as cf
  import multiprocessing as mp
  new = []
  if jobs:
    with cf.ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                max_tasks_per_child=10) as ex:
      new = list(ex.map(_worker, jobs, chunksize=1))
  preds = pd.concat([done] + new, ignore_index=True)
  preds.to_parquet(ckpt, index=False)
  tab_path = OUT / "posthoc_ablation.json"
  tab = json.loads(tab_path.read_text())
  tab["extra_variants"] = extra_variant_tables(preds, targets)
  _json(tab_path, tab)


def main(argv=None):
  ap = argparse.ArgumentParser()
  ap.add_argument("--workers", type=int, default=16)
  ap.add_argument("--n-draws", type=int, default=20)
  ap.add_argument("--blocks", default="lopo0,lopo2,temporal")
  ap.add_argument("--variants", default=",".join(MAIN_VARIANTS))
  ap.add_argument("--quick", action="store_true")
  ap.add_argument("--analyze-only", action="store_true")
  ap.add_argument("--append-extra", action="store_true",
                  help="fit EXTRA_VARIANTS on LOPO only and add `extra_variants` to "
                       "posthoc_ablation.json without touching its other keys")
  args = ap.parse_args(argv)
  blocks = tuple(args.blocks.split(","))
  variants = tuple(args.variants.split(","))
  if args.append_extra:
    run_extra(args.workers)
    return
  if args.analyze_only:
    cells, trials, targets, cells_exo, targets_exo = load_panel()
    _, tmetas = build_folds(cells, targets, ("temporal",) if "temporal" in blocks else (),
                            args.n_draws)
    preds = pd.read_parquet(OUT / "posthoc_ablation_preds.parquet")
    shipped = pd.read_parquet(SHIPPED)
    analyze(preds, cells, trials, targets, targets_exo, shipped, tmetas, False, variants)
    return
  run(args.workers, args.n_draws if not args.quick else 2, blocks, args.quick, variants)


if __name__ == "__main__":
  main()
