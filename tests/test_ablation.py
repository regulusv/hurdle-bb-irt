"""Tests for the post-hoc ablation (src/eval/run_ablation.py).

Run from the project root::

    .venv_repro/bin/pytest tests/test_ablation.py -q
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from src.eval import holdout_splits as hs  # noqa: E402
from src.eval import run_ablation as ra  # noqa: E402
from src.models.hurdle_bb_irt import HurdleBetaBinomialIRT, HurdleConfig  # noqa: E402
from src.models.synthetic import simulate_panel  # noqa: E402

PH3 = ROOT / "outputs" / "phase3"
COLS = ["pass_pow_k_raw", "pass_at_k_raw", "wedge_raw", "p1_raw"]


@pytest.fixture(scope="module")
def panel():
  return ra.load_panel()


@pytest.fixture(scope="module")
def tiny():
  tr = simulate_panel(seed=7, n_models=6, n_harnesses=5, n_pairs=14, n_tasks=24,
                      n_heldout_pairs=3)
  return tr


# ---------------------------------------------------------------------------
# Default variant == shipped model
# ---------------------------------------------------------------------------


def test_default_variant_equals_base_class(tiny):
  cfg = HurdleConfig(eb_iters=4)
  base = HurdleBetaBinomialIRT(cfg).fit(tiny.cells)
  var = ra.HurdleVariant(cfg).fit(tiny.cells)
  held = tiny.params["heldout_cells"]
  probe = pd.DataFrame({"K0_total": 2, "K0_clean": 1, "S0_sem": 1}, index=held.index)
  for kw in ({}, {"probe": probe, "mode": "total"}, {"probe": probe, "mode": "fresh"}):
    a = base.predict(held, 5, **kw)
    b = var.predict(held, 5, **kw)
    for c in a.columns:
      if a[c].dtype.kind == "f":
        assert (a[c].to_numpy() == b[c].to_numpy()).all(), c
  assert (base.x1.numpy() == var.x1.numpy()).all()
  assert (base.x2.numpy() == var.x2.numpy()).all()


def test_default_variant_reproduces_three_shipped_lopo_folds(panel):
  """The production worker path refits 3 shipped LOPO folds bit for bit."""
  import concurrent.futures as cf
  import multiprocessing as mp
  cells, trials, targets, _, _ = panel
  shipped = pd.read_parquet(ra.SHIPPED)
  folds = {f.name: f for f in hs.lopo_folds(cells, targets)}
  names = sorted({n.rsplit("|k0=", 1)[0] for n in folds})
  pick = [f"{names[0]}|k0=0", f"{names[1]}|k0=2", f"{names[len(names) // 2]}|k0=0"]
  jobs = [(n, "lopo", folds[n].k0, "a_hurdle", folds[n].train, folds[n].query) for n in pick]
  with cf.ProcessPoolExecutor(3, mp_context=mp.get_context("spawn")) as ex:
    outs = list(ex.map(ra._worker, jobs))
  for n, out in zip(pick, outs):
    s = shipped[(shipped.fold == n) & (shipped.model == "HurdleBBIRT")]
    m = out.merge(s, on=hs.KEYS, suffixes=("", "_s"))
    assert len(m) == len(s) == len(out) > 0
    for c in COLS:
      assert (m[c].to_numpy() == m[f"{c}_s"].to_numpy()).all(), (n, c)


# ---------------------------------------------------------------------------
# Each variant on a tiny synthetic panel
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", [v for v in ra.VARIANTS if v != "GLMM"])
def test_variant_runs_on_tiny_panel(variant, tiny):
  spec = ra.VARIANTS[variant]
  model = ra.HurdleVariant(HurdleConfig.fast(), stage1=spec["stage1"],
                           rho_terms=spec["rho_terms"],
                           fix_discrimination=spec.get("fix_discrimination", False))
  model.fit(tiny.cells)
  if spec.get("fix_discrimination"):
    assert (model.effects()["a"].numpy() == 1.0).all()
  held = tiny.params["heldout_cells"]
  probe = pd.DataFrame({"K0_total": 2, "K0_clean": 1, "S0_sem": 1}, index=held.index)
  for kw in ({}, {"probe": probe, "mode": "total"}):
    out = model.predict(held, 5, **kw)
    for c in COLS + ["p_all_survive_k", "pass_pow_k_sem"]:
      assert np.isfinite(out[c]).all(), (variant, c)
      assert out[c].between(-1e-12, 1 + 1e-12).all(), (variant, c)
  out = model.predict(held, 5)
  rho = out["rho_sem"].to_numpy()
  if spec["stage1"] == "none":
    assert np.allclose(out["s_mean"], 1.0) and np.allclose(out["p_all_survive_k"], 1.0)
    assert np.allclose(out["pass_pow_k_raw"], out["pass_pow_k_sem"])
  if spec["stage1"] == "betabinomial":
    assert 0.0 < model.rho_s < 1.0
  terms = set(spec["rho_terms"])
  df = out.assign(rho=rho)
  if not terms:
    assert np.ptp(rho) < 1e-12
  if "kappa" not in terms:  # rho must not depend on the model
    g = df.groupby(["harness_id", "task_id"])["rho"].agg(np.ptp)
    assert (g < 1e-12).all()
  if terms == {"kappa"}:  # rho depends on the model only
    assert (df.groupby("model_id")["rho"].agg(np.ptp) < 1e-12).all()


def test_bbstage1_beats_binomial_on_bimodal_survival():
  """With task-clustered aborts, BB Stage 1 predicts P(all 5 survive) better."""
  tr = simulate_panel(seed=11, n_models=6, n_harnesses=5, n_pairs=14, n_tasks=30)
  c = tr.cells.copy()
  rng = np.random.default_rng(0)
  # Make survival bimodal per cell: either every trial survives or most abort.
  bad = rng.random(len(c)) < 0.15
  c.loc[bad, "K_clean"] = np.minimum(c.loc[bad, "K_clean"], 1)
  c["S_sem"] = np.minimum(c["S_sem"], c["K_clean"])
  c["S_raw"] = c["S_sem"]
  obs = float((c["K_clean"] == c["K_total"]).mean())
  q = c[hs.KEYS]
  preds = {}
  for st in ("binomial", "betabinomial"):
    m = ra.HurdleVariant(HurdleConfig.fast(), stage1=st).fit(c)
    preds[st] = float(m.predict(q, 5)["p_all_survive_k"].mean())
  assert abs(preds["betabinomial"] - obs) < abs(preds["binomial"] - obs)


# ---------------------------------------------------------------------------
# Splits, data transforms, statistics
# ---------------------------------------------------------------------------


def test_temporal_multi_draw0_is_shipped_split(panel):
  cells, _, targets, _, _ = panel
  ship, _ = hs.temporal_anchor_folds(cells, targets)
  multi, metas = hs.temporal_anchor_folds_multi(cells, targets, n_draws=3)
  assert len(multi) == 6 and [m["draw"] for m in metas] == [0, 1, 2]
  for f in ship:
    g = next(x for x in multi if x.name == f"{f.name}|draw=0")
    pd.testing.assert_frame_equal(f.train, g.train)
    pd.testing.assert_frame_equal(f.query, g.query)
  q0 = {x.name: x for x in multi}
  t0 = set(q0["temporal_anchor|k0=0|draw=0"].query.task_id)
  t1 = set(q0["temporal_anchor|k0=0|draw=1"].query.task_id)
  assert t0 != t1
  for f in multi:
    hs.assert_no_leakage(f)


def test_exogenous_only_panel_and_disclosure(panel):
  cells, trials, targets, cells_exo, targets_exo = panel
  assert (cells_exo["K_clean"] == cells["K_total"] - cells["n_exogenous_aborts"]).all()
  assert (cells_exo["K_clean"] >= cells["K_clean"]).all()
  assert (cells_exo["S_sem"] <= cells_exo["K_clean"]).all()
  m = targets.merge(targets_exo, on=hs.KEYS, suffixes=("", "_e"))
  assert len(m) == len(targets) and (m["K0_clean_e"] >= m["K0_clean"]).all()
  assert (m["K0_clean_e"] <= m["K0_total"]).all()
  dc = ra.disclosure_counts(pd.read_parquet(ra.DATA / "trials_tb2.parquet"), cells, trials)
  assert dc["n_benign_exceptions_primary"] == 1484
  bs = dc["benign_by_source_and_type"]
  assert bs["harbor|AgentTimeoutError"] == 686
  assert bs["harbor|NonZeroAgentExitCodeError"] == 148
  assert bs["yoonholee|AgentTimeoutError"] == 650
  assert dc["exo_cell_counts_match_trials"]


def test_twoway_bootstrap_properties():
  rng = np.random.default_rng(1)
  n_t, n_p = 20, 8
  task = np.repeat(np.arange(n_t), n_p)
  pair = np.tile(np.arange(n_p), n_t)
  y = rng.random(n_t * n_p)
  a = y + rng.normal(0, 0.1, len(y))
  b = y + rng.normal(0, 0.3, len(y))
  r = ra.twoway_paired_bootstrap(a, b, y, task, pair, n_boot=2000, seed=3)
  assert r["diff"] < 0 and r["ci_high"] < 0 and r["p_two_sided"] < 0.01
  r2 = ra.twoway_paired_bootstrap(b, a, y, task, pair, n_boot=2000, seed=3)
  assert r2["diff"] == pytest.approx(-r["diff"])
  assert r2["p_two_sided"] == pytest.approx(r["p_two_sided"])
  same = ra.twoway_paired_bootstrap(a, a, y, task, pair, n_boot=500, seed=3)
  assert same["diff"] == 0.0 and same["p_two_sided"] == 1.0


# ---------------------------------------------------------------------------
# Artifacts
# ---------------------------------------------------------------------------


def _load(name):
  p = PH3 / name
  if not p.exists():
    pytest.fail(f"missing {p}; run python -m src.eval.run_ablation")
  return json.loads(p.read_text())


def test_ablation_artifacts():
  tab = _load("posthoc_ablation.json")
  meta = _load("posthoc_ablation_meta.json")
  rel = _load("posthoc_ablation_reliability.json")
  assert "POST HOC" in tab["label"]
  for key in ("lopo_k0=0", "lopo_k0=2"):
    b = tab["blocks"][key]
    assert b["meta"]["n_folds"] == 95
    assert set(ra.MAIN_VARIANTS) <= set(b["rmse"])
  for k0 in (0, 2):
    t = tab["blocks"][f"{ra.TEMPORAL_LABEL}_k0={k0}"]
    assert t["n_draws"] >= 20
  chk = meta["reproduces_shipped_a_hurdle"]
  assert chk["bit_identical"] and chk["n_folds_compared"] >= 190
  assert meta["disclosure"]["n_benign_exceptions_primary"] == 1484
  for key in ("lopo_k0=0", "lopo_k0=2"):
    assert {"a_hurdle", "b_hurdle_bbstage1", "c_bbirt_nohurdle"} <= set(rel["blocks"][key])
  ex = tab["extra_variants"]["f_bbirt_1pl"]
  for key in ("lopo_k0=0", "lopo_k0=2"):
    assert ex[key]["meta"]["n_folds"] == 95
    assert "f_bbirt_1pl" in ex[key]["vs_reference_task_x_pair"]["c_bbirt_nohurdle"]
