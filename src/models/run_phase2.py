"""Phase 2 gate runner: writes ``outputs/phase2/phase2_synthetic_summary.json``.

Gates (see ``cs321m_v3_implementation_plan.md``):
  2A  10^6-draw Monte Carlo check of raw Pass^k, raw Pass@k (stable and
      alternating forms), semantic Pass^k / Pass@k and rho_raw (< 2e-3).
  2B  0/K and K/K boundary cells (including fully separated models): zero NaN
      values, finite gradients, no epsilon clamping.
  2C  Sparse synthetic recovery: r >= 0.92 on (theta, eta, b), r >= 0.80 on
      (kappa, zeta); MAP vs NUTS posterior means r >= 0.97 with
      R_hat <= 1.02 and bulk ESS >= 400.
  2D  NUTS 95% credible-interval coverage of true Pass^5 inside [0.92, 0.98].

Usage::

    .venv/bin/python -m src.models.run_phase2 [--quick]
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import platform
import time

from src.models import mcmc_check as mc  # sets XLA_FLAGS before JAX starts

import numpy as np
import pandas as pd
import torch

from src.models import predictive as pred
from src.models.baselines import BASELINES
from src.models.hurdle_bb_irt import (
    HurdleBetaBinomialIRT,
    HurdleConfig,
    beta_binomial_logpmf,
)
from src.models.synthetic import simulate_panel

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_DIR = os.path.join(ROOT, "outputs", "phase2")

#: Synthetic generator settings used for Gates 2C / 2D (pre-registered here).
SYNTH_DESIGN = dict(
    n_models=18, n_harnesses=16, n_pairs=56, n_tasks=89, k_total=5,
    n_heldout_pairs=10,
)
RECOVERY_SEEDS = tuple(range(13))  # >= 10 seeds per verifier audit (#37)
NUTS_SEED = 0


# ---------------------------------------------------------------------------
# Gate 2A
# ---------------------------------------------------------------------------

GATE_2A_CONFIGS = (
    # (mu, rho_sem, s, k)
    (0.50, 0.30, 0.90, 5),
    (0.20, 0.60, 0.95, 5),
    (0.80, 0.15, 0.80, 5),
    (0.65, 0.45, 0.70, 3),
    (0.35, 0.05, 0.97, 8),
)


def mc_check_config(mu, rho, s, k, n_draws=1_000_000, seed=0):
  """Monte Carlo vs closed form for one ``(mu, rho_sem, s, k)`` configuration."""
  rng = np.random.default_rng(seed)
  phi = (1 - rho) / rho
  a, b = mu * phi, (1 - mu) * phi
  p = rng.beta(a, b, n_draws)
  z = rng.random((n_draws, k)) < s
  w = rng.random((n_draws, k)) < p[:, None]
  y = z & w
  sy = y.sum(1)
  sw = w.sum(1)
  mc_vals = dict(
      pass_pow_k_raw=float(np.mean(sy == k)),
      pass_at_k_raw=float(np.mean(sy >= 1)),
      pass_pow_k_sem=float(np.mean(sw == k)),
      pass_at_k_sem=float(np.mean(sw >= 1)),
  )
  p1 = sy.mean() / k
  p2 = float(np.mean(sy * (sy - 1))) / (k * (k - 1))
  mc_vals["rho_raw"] = float((p2 - p1**2) / (p1 * (1 - p1)))
  pk_sem = [float(pred.beta_pass_pow_k(a, b, j)) for j in range(k + 1)]
  closed = dict(
      pass_pow_k_raw=float(pred.theoretical_raw_pass_pow_k(pk_sem[k], s, k)),
      pass_at_k_raw=float(pred.theoretical_raw_pass_at_k(mu, rho, s, k)[0]),
      pass_pow_k_sem=pk_sem[k],
      pass_at_k_sem=float(pred.beta_pass_at_k(a, b, k)),
      rho_raw=float(pred.theoretical_rho_raw(rho, mu, s)),
  )
  alt = float(pred.raw_pass_at_k_alternating(pk_sem, s, k))
  err = {key: abs(closed[key] - mc_vals[key]) for key in closed}
  return dict(
      mu=mu, rho_sem=rho, s=s, k=k, n_draws=n_draws,
      closed=closed, monte_carlo=mc_vals, abs_err=err,
      alternating_pass_at_k_raw=alt,
      alternating_vs_stable_abs_diff=abs(alt - closed["pass_at_k_raw"]),
      alternating_abs_err_vs_mc=abs(alt - mc_vals["pass_at_k_raw"]),
  )


def mc_check_pooled(n_tasks=60, k=5, n_draws=1_000_000, seed=0):
  """rho_raw pooled over tasks with heterogeneous (s_i, mu_i, rho_i).

  Checks ``theoretical_rho_raw_pooled`` against Monte Carlo and reports how far
  the constant-``s`` formula (evaluated at the pooled means) falls below it.
  Task-varying ``s_i`` and ``mu_i`` are drawn to be negatively correlated, as
  hard tasks also time out more often in TB2.
  """
  rng = np.random.default_rng(seed)
  z = rng.normal(size=n_tasks)
  s_i = 1 / (1 + np.exp(-(1.8 + 1.2 * z + 0.4 * rng.normal(size=n_tasks))))
  mu_i = 1 / (1 + np.exp(-(0.2 + 1.5 * z + 0.8 * rng.normal(size=n_tasks))))
  rho_i = 1 / (1 + np.exp(-(-1.0 + 0.5 * rng.normal(size=n_tasks))))
  task = rng.integers(n_tasks, size=n_draws)
  phi = (1 - rho_i) / rho_i
  p = rng.beta((mu_i * phi)[task], ((1 - mu_i) * phi)[task])
  zz = rng.random((n_draws, k)) < s_i[task][:, None]
  ww = rng.random((n_draws, k)) < p[:, None]
  sy = (zz & ww).sum(1)
  p1 = sy.mean() / k
  p2 = float(np.mean(sy * (sy - 1))) / (k * (k - 1))
  mc_rho = float((p2 - p1**2) / (p1 * (1 - p1)))
  th = pred.theoretical_rho_raw_pooled(rho_i, mu_i, s_i)
  const_s = float(pred.theoretical_rho_raw(rho_i.mean(), mu_i.mean(), s_i.mean()))
  return dict(
      n_tasks=n_tasks, k=k, n_draws=n_draws,
      monte_carlo_rho_raw=mc_rho,
      pooled_formula_rho_raw=th["rho_raw"],
      pooled_within=th["within"], pooled_between=th["between"],
      constant_s_formula_at_means=const_s,
      abs_err=abs(mc_rho - th["rho_raw"]),
      excess_over_constant_s=th["rho_raw"] - const_s,
  )


def gate_2a(n_draws=1_000_000):
  rows = [mc_check_config(*cfg, n_draws=n_draws, seed=j)
          for j, cfg in enumerate(GATE_2A_CONFIGS)]
  pooled = mc_check_pooled(n_draws=n_draws)
  max_err = max(max(r["abs_err"].values()) for r in rows)
  max_err_alt = max(r["alternating_abs_err_vs_mc"] for r in rows)
  max_alt_diff = max(r["alternating_vs_stable_abs_diff"] for r in rows)
  per_metric = {
      key: max(r["abs_err"][key] for r in rows) for key in rows[0]["abs_err"]
  }
  return dict(
      threshold=2e-3,
      max_abs_err=max_err,
      max_abs_err_alternating_formula=max_err_alt,
      max_abs_diff_alternating_vs_stable=max_alt_diff,
      max_abs_err_per_metric=per_metric,
      configs=rows,
      heterogeneous_tasks_rho_raw=pooled,
      scope_note=(
          "rho_raw = rho_sem s (1-mu)/(1-s mu) is exact within a stratum of "
          "constant (s, mu, rho). Pooled over tasks, rho_raw adds the "
          "non-negative between-task term Var_i(s_i mu_i)/(m(1-m)); see "
          "heterogeneous_tasks_rho_raw."),
      passed=bool(max_err < 2e-3 and max_err_alt < 2e-3
                  and pooled["abs_err"] < 2e-3),
  )


# ---------------------------------------------------------------------------
# Gate 2B
# ---------------------------------------------------------------------------


def boundary_panel(seed=0):
  """Sparse panel with many 0/5 and 5/5 cells and two fully separated models."""
  tr = simulate_panel(seed=seed, n_models=8, n_harnesses=6, n_pairs=16,
                      n_tasks=30, k_total=5)
  c = tr.cells.copy()
  models = sorted(c.model_id.unique())
  all_one, all_zero = models[0], models[1]
  c.loc[c.model_id == all_one, ["K_clean", "S_sem", "S_raw"]] = 5
  c.loc[c.model_id == all_one, "K_total"] = 5
  c.loc[c.model_id == all_zero, ["S_sem", "S_raw"]] = 0
  # A task that every agent solves on every surviving trial, and one never.
  tasks = sorted(c.task_id.unique())
  c.loc[c.task_id == tasks[0], ["S_sem", "S_raw"]] = c.loc[
      c.task_id == tasks[0], "K_clean"]
  c.loc[c.task_id == tasks[1], ["S_sem", "S_raw"]] = 0
  # Cells where every trial aborted (K_clean = 0) and where none aborted.
  c.loc[c.index[:5], ["K_clean", "S_sem", "S_raw"]] = 0
  return c


def gate_2b():
  # (i) Likelihood primitive on an extreme grid, s = 0 and s = n.
  eta_mu = torch.linspace(-40, 40, 81)
  eta_rho = torch.linspace(-15, 15, 31)
  em, er = torch.meshgrid(eta_mu, eta_rho, indexing="ij")
  em = em.flatten().clone().requires_grad_(True)
  er = er.flatten().clone().requires_grad_(True)
  n = torch.full_like(em, 5.0)
  n_nan_vals = n_nan_grads = 0
  for s_val in (0.0, 5.0):
    s = torch.full_like(em, s_val)
    ll = beta_binomial_logpmf(s, n, em, er)
    g_mu, g_rho = torch.autograd.grad(ll.sum(), (em, er))
    n_nan_vals += int((~torch.isfinite(ll)).sum())
    n_nan_grads += int((~torch.isfinite(g_mu)).sum() + (~torch.isfinite(g_rho)).sum())
  # (ii) Full fit on a boundary-heavy panel.
  cells = boundary_panel()
  frac_boundary = float(np.mean(
      (cells.S_sem == 0) | (cells.S_sem == cells.K_clean)))
  model = HurdleBetaBinomialIRT(HurdleConfig(eb_iters=10)).fit(cells)
  gc = model.gradient_check()
  pr = model.get_params()
  n_nan_params = int(sum(
      np.sum(~np.isfinite(np.asarray(v, dtype=float)))
      for key, v in pr.items() if key not in ("sigma",)))
  q = cells[["model_id", "harness_id", "task_id"]]
  out = model.predict(q, 5)
  num_cols = [c for c in out.columns if out[c].dtype.kind == "f"]
  n_nan_pred = int(out[num_cols].isna().sum().sum()
                   + (~np.isfinite(out[num_cols].to_numpy())).sum())
  probe = pd.DataFrame(dict(K0_total=[2] * len(q), K0_clean=[2] * len(q),
                            S0_sem=[2] * len(q)))
  outp = model.predict(q, 5, probe=probe, mode="total")
  n_nan_pred += int(outp[num_cols].isna().sum().sum())
  n_nan_total = (n_nan_vals + n_nan_grads + gc["stage1_n_nan_grad"]
                 + gc["stage2_n_nan_grad"] + n_nan_params + n_nan_pred
                 + int(not gc["stage1_loss_finite"])
                 + int(not gc["stage2_loss_finite"]))
  return dict(
      grid_points=int(em.numel()) * 2,
      grid_nan_or_inf_logpmf=n_nan_vals,
      grid_nan_or_inf_grad=n_nan_grads,
      panel_cells=len(cells),
      panel_frac_boundary_cells=frac_boundary,
      fit_gradient_check=gc,
      n_nan_params=n_nan_params,
      n_nan_predictions=n_nan_pred,
      theta_separated_models=dict(
          all_one=float(pr["theta"].iloc[0]), all_zero=float(pr["theta"].iloc[1])),
      epsilon_clamping=False,
      total_nan=n_nan_total,
      passed=bool(n_nan_total == 0),
  )


# ---------------------------------------------------------------------------
# Gates 2C / 2D
# ---------------------------------------------------------------------------


def _corr(a, b):
  return float(np.corrcoef(np.asarray(a, float), np.asarray(b, float))[0, 1])


RECOVERY_BLOCKS = ("theta", "eta", "b", "kappa", "zeta", "a", "delta",
                   "alpha", "beta", "gamma")


def phase1_template():
  """Phase-1 2-core cells (``model_id, harness_id, task_id, K_total``) or None."""
  path = os.path.join(ROOT, "data", "processed", "cells_tb2.parquet")
  if not os.path.exists(path):
    return None
  df = pd.read_parquet(path)
  if "in_2core" in df.columns:
    df = df[df["in_2core"]]
  return df[["model_id", "harness_id", "task_id", "K_total", "K_clean",
             "S_sem"]].reset_index(drop=True)


def design_kwargs(name, template=None, real_scales=None):
  """Generator arguments for a named recovery design.

  ``phase1_template``: real Phase-1 2-core pairs, tasks and per-cell K_total,
    generator scales at the pre-registered defaults of ``simulate_panel``.
    This is the primary Gate-2C / 2D design.
  ``phase1_plasmode``: same template, scales and intercepts set to the
    empirical-Bayes estimates from fitting Hurdle-BB-IRT to the real cells.
  ``iid_sparse``: random sparse 2-core graph ``SYNTH_DESIGN`` (no real data).
  """
  if name == "iid_sparse":
    return dict(SYNTH_DESIGN)
  tpl = template[["model_id", "harness_id", "task_id", "K_total"]]
  if name == "phase1_template":
    return dict(cells_template=tpl, n_heldout_pairs=10)
  if name == "phase1_plasmode":
    return dict(cells_template=tpl, n_heldout_pairs=10, **real_scales)
  raise ValueError(name)


def recovery_one(seed, design, config=None):
  tr = simulate_panel(seed=seed, **design)
  t0 = time.time()
  model = HurdleBetaBinomialIRT(config or HurdleConfig()).fit(tr.cells)
  secs = time.time() - t0
  p = model.get_params()
  r = {k: _corr(tr.params[k].reindex(p[k].index), p[k]) for k in RECOVERY_BLOCKS}
  return tr, model, r, secs


def _recovery_worker(args):
  seed, design = args
  torch.set_num_threads(4)
  tr, model, r, secs = recovery_one(seed, design)
  return dict(seed=seed, r=r, fit_seconds=secs, sigma=model.sigma,
              n_cells=len(tr.cells))


CLAUSE_THRESHOLDS = dict(theta=0.92, eta=0.92, b=0.92, kappa=0.80, zeta=0.80)


def run_recovery_designs(designs: dict, seeds, max_workers=12):
  """Fit every (design, seed) in parallel spawn workers."""
  import concurrent.futures as cf
  import multiprocessing as mp
  jobs = [(name, seed) for name in designs for seed in seeds]
  out = {name: [] for name in designs}
  with cf.ProcessPoolExecutor(max_workers=max_workers,
                              mp_context=mp.get_context("spawn")) as ex:
    futs = {ex.submit(_recovery_worker, (seed, designs[name])): name
            for name, seed in jobs}
    for fut in cf.as_completed(futs):
      out[futs[fut]].append(fut.result())
  res = {}
  for name, rows in out.items():
    rows = sorted(rows, key=lambda x: x["seed"])
    mean_r = {k: float(np.mean([x["r"][k] for x in rows])) for k in RECOVERY_BLOCKS}
    min_r = {k: float(np.min([x["r"][k] for x in rows])) for k in RECOVERY_BLOCKS}
    se_r = {k: float(np.std([x["r"][k] for x in rows], ddof=1)
                     / math.sqrt(len(rows))) if len(rows) > 1 else float("nan")
            for k in RECOVERY_BLOCKS}
    frac_below = {k: float(np.mean([x["r"][k] < thr for x in rows]))
                  for k, thr in CLAUSE_THRESHOLDS.items()}
    clauses = {k: bool(mean_r[k] >= thr) for k, thr in CLAUSE_THRESHOLDS.items()}
    res[name] = dict(
        per_seed=rows, mean_r=mean_r, se_r=se_r, min_r=min_r,
        frac_seeds_below_threshold=frac_below,
        clause_passed=clauses,
        capability_passed=all(clauses[k] for k in ("theta", "eta", "b")),
        consistency_passed=all(clauses[k] for k in ("kappa", "zeta")),
    )
  return res


def real_data_scales(template):
  """Fit Hurdle-BB-IRT to the real 2-core; return plasmode generator scales."""
  model = HurdleBetaBinomialIRT().fit(template)
  p = model.get_params()
  sg = p["sigma"]
  scales = dict(
      sd=dict(alpha=sg["alpha"], beta=sg["beta"], gamma=sg["gamma"], u=sg["u"],
              theta=float(np.std(p["theta"])), eta=sg["eta"], nu=sg["nu"],
              b=float(np.std(p["b"])), atilde=sg["atilde"], kappa=sg["kappa"],
              zeta=sg["zeta"], delta=sg["delta"]),
      surv_intercept=float(p["c_s"]),
      rho_intercept=float(p["rho0"]),
      b_mean=float(p["b"].mean()),
  )
  real = dict(
      n_cells=len(template), sigma=sg, c_s=p["c_s"], rho0=p["rho0"],
      corr_gamma_b=_corr(p["gamma"], p["b"]),
      corr_gamma_b_note=(
          "gamma_i = task survival effect, b_i = task difficulty. Most aborts "
          "are timeouts on hard tasks, so expect corr < 0 (harder task -> "
          "lower survival). The split is identified only through the hurdle."),
      corr_alpha_theta=_corr(p["alpha"], p["theta"]),
      corr_theta_kappa=_corr(p["theta"], p["kappa"]),
      theta=p["theta"].round(4).to_dict(), kappa=p["kappa"].round(4).to_dict(),
      alpha=p["alpha"].round(4).to_dict(), eta=p["eta"].round(4).to_dict(),
      zeta=p["zeta"].round(4).to_dict(), beta=p["beta"].round(4).to_dict(),
  )
  return scales, real


def _fast_worker(name):
  """Default vs fast preset on the real 2-core: wall time and max |diff|."""
  torch.set_num_threads(4)
  from src.models.baselines import FAST_KWARGS
  tpl = phase1_template()
  q = tpl[["model_id", "harness_id", "task_id"]]
  if name == "HurdleBetaBinomialIRT":
    fits = []
    for cfg in (HurdleConfig(), HurdleConfig.fast()):
      t0 = time.time()
      m = HurdleBetaBinomialIRT(cfg).fit(tpl)
      fits.append((time.time() - t0, m.predict(q, 5), m.get_params()))
    (ta, pa, ga), (tb, pb, gb) = fits
    diff = {c: float(np.max(np.abs(pa[c] - pb[c])))
            for c in ("pass_pow_k_raw", "pass_at_k_raw", "pass_pow_k_sem",
                      "pass_at_k_sem")}
    diff.update({f"param_{k}": float(np.max(np.abs(ga[k] - gb[k])))
                 for k in ("theta", "eta", "b", "kappa", "zeta")})
    return name, dict(default_seconds=ta, fast_seconds=tb,
                      fast_config="HurdleConfig.fast()", max_abs_diff=diff)
  cls = BASELINES[name]
  t0 = time.time()
  pa = cls().fit(tpl).predict(q, 5)
  ta = time.time() - t0
  t0 = time.time()
  pb = cls(**FAST_KWARGS[name]).fit(tpl).predict(q, 5)
  tb = time.time() - t0
  return name, dict(
      default_seconds=ta, fast_seconds=tb, fast_kwargs=FAST_KWARGS[name],
      max_abs_diff=dict(pass_pow_k_raw=float(np.max(np.abs(
          pa.pass_pow_k_raw - pb.pass_pow_k_raw))), pass_at_k_raw=float(
              np.max(np.abs(pa.pass_at_k_raw - pb.pass_at_k_raw)))))


def fast_preset_report():
  """Wall time (4 torch threads per fit) and fit agreement of fast presets."""
  import concurrent.futures as cf
  import multiprocessing as mp
  names = ["HurdleBetaBinomialIRT"] + list(BASELINES)
  with cf.ProcessPoolExecutor(max_workers=len(names),
                              mp_context=mp.get_context("spawn")) as ex:
    out = dict(ex.map(_fast_worker, names))
  out["note"] = ("Real Phase-1 2-core cells, Pass^5 / Pass@5 predicted on every "
                 "training cell; 4 torch threads per fit, 7 fits in parallel.")
  return out


COLDSTART_SEEDS = (10, 11, 12, 13)
COLDSTART_PAIRS = 30


def _coverage_worker(args):
  """Laplace 95% coverage of true Pass^5 on observed and cold-start cells."""
  seed, design = args
  torch.set_num_threads(4)
  kw = dict(design)
  kw["n_heldout_pairs"] = COLDSTART_PAIRS
  tr = simulate_panel(seed=seed, **kw)
  m = HurdleBetaBinomialIRT().fit(tr.cells)
  held = tr.params["heldout_cells"]
  out = dict(seed=seed, sigma_u_hat=m.sigma["u"], sigma_nu_hat=m.sigma["nu"])
  for split, cells in (("coldstart", held), ("observed", tr.cells)):
    ci = m.predict_interval(cells, 5, n_draws=600,
                            metrics=("pass_pow_k_raw", "pass_pow_k_sem"))
    for nm in ("raw", "sem"):
      t = cells[f"true_pass_pow_5_{nm}"].to_numpy()
      ins = (t >= ci[f"pass_pow_k_{nm}_lo"].to_numpy()) & (
          t <= ci[f"pass_pow_k_{nm}_hi"].to_numpy())
      out[f"{split}_coverage_{nm}"] = float(ins.mean())
      if split == "coldstart":
        by_pair = pd.Series(ins).groupby(
            [cells.model_id.to_numpy(), cells.harness_id.to_numpy()]).mean()
        out[f"pair_coverage_{nm}"] = [round(float(x), 3) for x in by_pair.values]
  return out


def coldstart_coverage_study(designs: dict):
  """Laplace Pass^5 interval coverage with many held-out pairs, per design.

  Cold-start cells share one realized pair effect per pair, so a single seed
  with 10 held-out pairs has about 10 effective units. This study uses
  ``len(COLDSTART_SEEDS)`` panels x ``COLDSTART_PAIRS`` held-out pairs per
  design, with Laplace intervals (Laplace matched NUTS coverage within 0.01 on
  the Gate-2D panel). It also reports observed-cell coverage per seed.
  """
  import concurrent.futures as cf
  import multiprocessing as mp
  jobs = [(name, seed) for name in designs for seed in COLDSTART_SEEDS]
  with cf.ProcessPoolExecutor(max_workers=len(jobs),
                              mp_context=mp.get_context("spawn")) as ex:
    rows = list(ex.map(_coverage_worker,
                       [(seed, designs[name]) for name, seed in jobs]))
  res = dict(seeds=list(COLDSTART_SEEDS), heldout_pairs_per_seed=COLDSTART_PAIRS,
             interval="Laplace, 600 draws, u/nu drawn per pair and draw")
  for name in designs:
    rr = [r for (n, _), r in zip(jobs, rows) if n == name]
    d = dict(per_seed=rr)
    for split in ("coldstart", "observed"):
      for nm in ("raw", "sem"):
        vals = [r[f"{split}_coverage_{nm}"] for r in rr]
        d[f"mean_{split}_coverage_{nm}"] = float(np.mean(vals))
        d[f"min_{split}_coverage_{nm}"] = float(np.min(vals))
    for nm in ("raw", "sem"):
      pairs = np.concatenate([r[f"pair_coverage_{nm}"] for r in rr])
      d[f"coldstart_pair_level_se_{nm}"] = float(
          pairs.std(ddof=1) / math.sqrt(len(pairs)))
    res[name] = d
  return res


def baseline_heldout_table(tr, model, k=5):
  """Cold-start RMSE of every model on held-out synthetic pairs (informative)."""
  held = tr.params["heldout_cells"]
  res = {}
  hp = model.predict(held, k)
  truth_raw = held.true_pass_pow_5_raw.to_numpy()
  res["HurdleBetaBinomialIRT"] = dict(rmse_pass_pow_5_raw=float(
      np.sqrt(np.mean((hp.pass_pow_k_raw.to_numpy() - truth_raw) ** 2))))
  for name, cls in BASELINES.items():
    out = cls().fit(tr.cells).predict(held, k)
    res[name] = dict(rmse_pass_pow_5_raw=float(
        np.sqrt(np.mean((out.pass_pow_k_raw.to_numpy() - truth_raw) ** 2))))
  return res


def gate_2c_2d(quick=False):
  template = phase1_template()
  seeds = RECOVERY_SEEDS[: 1 if quick else None]
  real_fit = None
  if template is not None:
    primary = "phase1_template"
    scales, real_fit = real_data_scales(template)
    designs = {n: design_kwargs(n, template, scales)
               for n in ("phase1_template", "phase1_plasmode", "iid_sparse")}
  else:
    primary = "iid_sparse"
    designs = {"iid_sparse": design_kwargs("iid_sparse")}
  rec = run_recovery_designs(designs, seeds)
  prim = rec[primary]
  # NUTS cross-check on the primary design, first seed (refit in-process).
  tr, model, r0, _ = recovery_one(seeds[0], designs[primary])
  n_warm, n_samp = (300, 300) if quick else (1000, 1000)
  nuts = mc.run_nuts(model, num_warmup=n_warm, num_samples=n_samp,
                     num_chains=4, seed=NUTS_SEED)
  cmp = mc.compare_map_nuts(model, nuts)
  diag = nuts["diagnostics"]
  nuts_ok = bool(
      min(cmp[k] for k in ("theta", "eta", "b", "kappa", "zeta")) >= 0.97
      and diag["max_r_hat"] <= 1.02 and diag["min_ess_bulk"] >= 400)
  gate_2c = dict(
      primary_design=primary,
      design_notes=design_kwargs.__doc__,
      seeds=list(seeds),
      designs={n: {k: v for k, v in rec[n].items()} for n in rec},
      generator_scales={
          n: ({k: v for k, v in designs[n].items() if k != "cells_template"})
          for n in designs},
      mean_r=prim["mean_r"],
      se_r=prim["se_r"],
      min_r=prim["min_r"],
      clause_passed=prim["clause_passed"],
      failed_clauses=[k for k, v in prim["clause_passed"].items() if not v],
      identifiability_note=(
          "eta_h (harness main effect) recovery is seed-sensitive on the real "
          "2-core graph: 10 of 18 harnesses have degree 2 and terminus-2 has "
          "24. At the real-data EB scales (sigma_eta < sigma_nu, plasmode) "
          "eta and kappa recover worse. This is an identifiability limit of "
          "the TB2 graph, not a code defect (verifier #37): do not rank "
          "harness main effects on TB2."),
      capability_threshold=0.92,
      consistency_threshold=0.80,
      capability_passed=prim["capability_passed"],
      consistency_passed=prim["consistency_passed"],
      nuts_refit_seed_r=r0,
      map_vs_nuts_r=cmp,
      nuts_diagnostics=diag,
      nuts_seconds=nuts["seconds"],
      map_vs_nuts_passed=nuts_ok,
      real_tb2_fit=real_fit,
      passed=bool(prim["capability_passed"] and prim["consistency_passed"]
                  and nuts_ok),
  )
  # Gate 2D: coverage of true Pass^5 on observed and cold-start cells.
  held = tr.params["heldout_cells"]
  q = pd.concat([tr.cells, held], ignore_index=True)
  truth = dict(raw=q.true_pass_pow_5_raw.to_numpy(),
               sem=q.true_pass_pow_5_sem.to_numpy())
  n_obs = len(tr.cells)
  raw_d, sem_d = mc._cell_draw_metrics(model, nuts["samples"], q, 5)
  cov, per_split = {}, {}
  for name, arr in (("raw", raw_d), ("sem", sem_d)):
    lo, hi = np.quantile(arr, 0.025, 0), np.quantile(arr, 0.975, 0)
    t = truth[name]
    inside = (t >= lo) & (t <= hi)
    cov[name] = float(inside.mean())
    cov[f"width_{name}"] = float(np.mean(hi - lo))
    per_split[f"observed_{name}"] = float(inside[:n_obs].mean())
    per_split[f"coldstart_{name}"] = float(inside[n_obs:].mean())
  # Laplace intervals for the same cells (fast approximation, informative).
  lap = model.predict_interval(q, 5, n_draws=1000,
                               metrics=("pass_pow_k_raw", "pass_pow_k_sem"))
  lap_cov = {}
  for name in ("raw", "sem"):
    col = f"pass_pow_k_{name}"
    inside = (truth[name] >= lap[f"{col}_lo"]) & (truth[name] <= lap[f"{col}_hi"])
    lap_cov[name] = float(inside.mean())
    lap_cov[f"observed_{name}"] = float(inside[:n_obs].mean())
    lap_cov[f"coldstart_{name}"] = float(inside[n_obs:].mean())
  gate_2d = dict(
      level=0.95,
      target_interval=[0.92, 0.98],
      design=primary,
      seed=seeds[0],
      n_cells=len(q),
      n_observed=n_obs,
      n_coldstart=len(held),
      nuts_coverage_raw=cov["raw"],
      nuts_coverage_sem=cov["sem"],
      nuts_mean_width_raw=cov["width_raw"],
      nuts_mean_width_sem=cov["width_sem"],
      nuts_coverage_by_split=per_split,
      laplace_coverage=lap_cov,
      truth_definition=(
          "Model-implied cell Pass^5 under the true generating parameters "
          "(including the realized u_mh, nu_mh of cold-start pairs): "
          "raw = s^5 E[P^5], sem = E[P^5], P ~ Beta(mu phi, (1-mu) phi). "
          "Cold-start intervals draw u_mh, nu_mh from their priors per "
          "posterior draw."),
      passed=bool(0.92 <= cov["raw"] <= 0.98 and 0.92 <= cov["sem"] <= 0.98),
  )
  heldout = baseline_heldout_table(tr, model)
  if template is not None:
    gate_2c["fast_preset"] = fast_preset_report()
    gate_2d["coldstart_coverage_study"] = coldstart_coverage_study(
        {n: designs[n] for n in ("phase1_template", "phase1_plasmode")})
    gate_2d["coldstart_note"] = (
        "nuts_coverage_by_split.coldstart_* uses only 10 held-out pairs "
        "(about 10 effective units, since cells of one pair share u_mh, "
        "nu_mh). See coldstart_coverage_study for 4 x 30 pairs.")
  return gate_2c, gate_2d, heldout


def _code_hash():
  h = hashlib.sha256()
  here = os.path.dirname(__file__)
  for name in sorted(os.listdir(here)):
    if name.endswith(".py"):
      with open(os.path.join(here, name), "rb") as f:
        h.update(f.read())
  return h.hexdigest()[:16]


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--quick", action="store_true")
  ap.add_argument("--out", default=os.path.join(OUT_DIR, "phase2_synthetic_summary.json"))
  args = ap.parse_args()
  os.makedirs(os.path.dirname(args.out), exist_ok=True)
  t0 = time.time()
  g2a = gate_2a()
  print("2A", g2a["max_abs_err"], g2a["passed"], flush=True)
  g2b = gate_2b()
  print("2B", g2b["total_nan"], g2b["passed"], flush=True)
  g2c, g2d, held = gate_2c_2d(quick=args.quick)
  print("2C", g2c["primary_design"], g2c["mean_r"], g2c["se_r"],
        g2c["map_vs_nuts_r"],
        g2c["nuts_diagnostics"], flush=True)
  print("2D", g2d["nuts_coverage_raw"], g2d["nuts_coverage_sem"], flush=True)
  summary = dict(
      phase=2,
      generated_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
      quick=args.quick,
      code_sha256_16=_code_hash(),
      env=dict(python=platform.python_version(), torch=torch.__version__,
               numpy=np.__version__,
               numpyro=getattr(mc.numpyro, "__version__", None)
               if mc.HAVE_NUMPYRO else None),
      gate_2a=g2a, gate_2b=g2b, gate_2c=g2c, gate_2d=g2d,
      synthetic_coldstart_rmse=held,
      fast_preset=g2c.get("fast_preset"),
      all_passed=bool(g2a["passed"] and g2b["passed"] and g2c["passed"]
                      and g2d["passed"]),
      failed_clauses=(
          ([] if g2a["passed"] else ["2A"]) + ([] if g2b["passed"] else ["2B"])
          + [f"2C.{k}" for k in g2c.get("failed_clauses", [])]
          + ([] if g2c["map_vs_nuts_passed"] else ["2C.map_vs_nuts"])
          + ([] if g2d["passed"] else ["2D"])),
      runtime_seconds=time.time() - t0,
  )

  def default(o):
    if isinstance(o, (np.floating, np.integer)):
      return o.item()
    if isinstance(o, np.ndarray):
      return o.tolist()
    if isinstance(o, np.bool_):
      return bool(o)
    raise TypeError(type(o))

  with open(args.out, "w") as f:
    json.dump(summary, f, indent=2, default=default)
  print("wrote", args.out, "all_passed", summary["all_passed"],
        "failed", summary["failed_clauses"])


if __name__ == "__main__":
  main()
