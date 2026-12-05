"""Phase 3 tests: unit checks for src/eval and src/design, then Gates 3A-3C.

Unit tests need no data. Gate tests read outputs/phase3/*.json written by
`python -m src.eval.run_phase3` and skip if those files are absent.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.design import cost_allocator as ca  # noqa: E402
from src.eval import holdout_splits as hs  # noqa: E402
from src.eval import metrics as mt  # noqa: E402
from src.eval import stratified_bounds as sb  # noqa: E402

OUT = ROOT / "outputs" / "phase3"


# ---------------------------------------------------------------------------
# metrics.py
# ---------------------------------------------------------------------------


def _brute_pass(n, c, k, all_pass):
    outcomes = [1] * c + [0] * (n - c)
    combos = list(itertools.combinations(range(n), k))
    if all_pass:
        return np.mean([all(outcomes[j] for j in cmb) for cmb in combos])
    return np.mean([any(outcomes[j] for j in cmb) for cmb in combos])


@pytest.mark.parametrize("n", [5, 7])
@pytest.mark.parametrize("k", [1, 3, 5])
def test_unbiased_estimators_match_enumeration(n, k):
    for c in range(n + 1):
        assert mt.unbiased_pass_at_k([n], [c], k)[0] == pytest.approx(_brute_pass(n, c, k, False))
        assert mt.unbiased_pass_pow_k([n], [c], k)[0] == pytest.approx(_brute_pass(n, c, k, True))


def test_paired_bootstrap_detects_better_predictor():
    rng = np.random.default_rng(0)
    clusters = np.repeat(np.arange(60), 10)
    y = rng.binomial(1, 0.5, size=600).astype(float)
    good = np.clip(y * 0.7 + 0.15 + rng.normal(0, 0.05, 600), 0, 1)
    bad = np.full(600, 0.5)
    r = mt.paired_cluster_bootstrap_rmse(good, bad, y, clusters, n_boot=500, seed=1)
    assert r.diff < 0 and r.p_value < 0.01
    r2 = mt.paired_cluster_bootstrap_rmse(bad, bad, y, clusters, n_boot=200, seed=1)
    assert r2.diff == 0 and r2.p_value == 1.0


def test_rmse_cluster_ci_contains_point():
    rng = np.random.default_rng(3)
    y = rng.uniform(size=300)
    p = y + rng.normal(0, 0.1, 300)
    lo, hi = mt.rmse_cluster_ci(p, y, np.repeat(np.arange(30), 10), n_boot=300)
    assert lo <= mt.rmse(p, y) <= hi


# ---------------------------------------------------------------------------
# stratified_bounds.py
# ---------------------------------------------------------------------------


def test_identified_interval_contains_truth_and_collapses_for_small_k():
    rng = np.random.default_rng(0)
    p = rng.beta(0.3, 0.8, size=400)
    for k in (2, 4):
        r = sb.identified_interval(p, n=4, k=k, grid_size=801)
        truth = np.mean(1 - (1 - p) ** k)
        assert r.width < 2e-3  # k <= n is point-identified
        assert r.lower - 2e-3 <= truth <= r.upper + 2e-3
    r64 = sb.identified_interval(p, n=4, k=64, grid_size=801)
    truth64 = np.mean(1 - (1 - p) ** 64)
    assert r64.lower - 1e-6 <= truth64 <= r64.upper + 1e-6
    assert r64.width > 0.05  # k > n is only partially identified


def test_stratified_identified_set_is_inside_pooled():
    rng = np.random.default_rng(1)
    b = rng.normal(0, 2, 200)
    p = 1 / (1 + np.exp(b))
    strata = sb.difficulty_strata(b, 4)
    pooled = sb.identified_interval(p, 4, 64, None, 401)
    strat = sb.identified_interval(p, 4, 64, strata, 401)
    assert strat.lower >= pooled.lower - 1e-6
    assert strat.upper <= pooled.upper + 1e-6


def test_joint_stratified_bound_never_wider_than_pooled_at_half_alpha():
    rng = np.random.default_rng(2)
    p = rng.beta(0.5, 0.5, 120)
    counts = rng.binomial(4, p)
    strata = sb.difficulty_strata(-p + rng.normal(0, 0.1, 120), 4)
    joint, _ = sb.stratified_bounds(counts, 4, strata, 64, alpha=0.05, grid_size=401, joint=True)
    pooled_half = sb.pooled_bounds(counts, 4, 64, alpha=0.025, grid_size=401)
    assert joint.width <= pooled_half.width + 1e-6


def test_rasch_recovers_difficulty_order():
    rng = np.random.default_rng(4)
    th = np.array([-1.0, 0.0, 1.0, 2.0])
    b = rng.normal(0, 1.5, 80)
    n = np.full((4, 80), 50)
    c = rng.binomial(n, 1 / (1 + np.exp(-(th[:, None] - b[None, :]))))
    _, bh = sb.fit_binomial_rasch(c, n)
    assert np.corrcoef(b, bh)[0, 1] > 0.95


# ---------------------------------------------------------------------------
# holdout_splits.py
# ---------------------------------------------------------------------------


def _toy_panel(seed=0):
    rng = np.random.default_rng(seed)
    pairs = [("m0", "h0"), ("m0", "h1"), ("m1", "h0"), ("m1", "h1"), ("m2", "h1"), ("m2", "h2"), ("m0", "h2")]
    rows, trials = [], []
    for j, (m, h) in enumerate(pairs):
        for t in range(6):
            z = rng.binomial(1, 0.9, 5)
            y = z * rng.binomial(1, 0.5, 5)
            for r in range(5):
                trials.append(dict(model_id=m, harness_id=h, task_id=f"t{t}", trial_idx=r, Z_survive=int(z[r]),
                                   Y_raw=int(y[r]), cost_usd=0.1, cost_cents_logged=10.0 if r % 2 else np.nan,
                                   started_at=f"2026-01-{j + 1:02d}T00:00:00"))
            rows.append(dict(model_id=m, harness_id=h, task_id=f"t{t}", K_total=5, K_clean=int(z.sum()),
                             S_sem=int(y.sum()), S_raw=int(y.sum()), in_2core=True,
                             is_non_bridge_2core=(m, h) != ("m2", "h1"), started_at=f"2026-01-{j + 1:02d}T00:00:00"))
    return pd.DataFrame(rows), pd.DataFrame(trials)


def test_targets_and_probes_are_consistent():
    cells, trials = _toy_panel()
    tg = hs.build_target_cells(trials, k=5, k0=2)
    merged = tg.merge(cells, on=hs.KEYS)
    assert (merged.S5 == merged.S_sem).all()
    assert (tg.K0_total == 2).all() and (tg.S_rem + tg.S0_sem == tg.S5).all()
    assert not tg.cost_logged_all.any()  # every cell has unlogged trials


def test_lopo_folds_have_no_leakage():
    cells, trials = _toy_panel()
    tg = hs.build_target_cells(trials)
    folds = list(hs.lopo_folds(cells, tg))
    assert len(folds) == 2 * 6  # 6 non-bridge pairs x {K0=0, K0=2}
    for f in folds:
        hs.assert_no_leakage(f)
        m, h = f.query.model_id.iloc[0], f.query.harness_id.iloc[0]
        held = f.train[(f.train.model_id == m) & (f.train.harness_id == h)]
        if f.k0 == 0:
            assert held.empty
        else:
            assert (held.K_total == 2).all() and len(held) == len(f.query)


def test_temporal_anchor_folds_have_no_leakage():
    cells, trials = _toy_panel()
    tg = hs.build_target_cells(trials)
    folds, meta = hs.temporal_anchor_folds(cells, tg, train_frac=0.7, anchor_frac=0.34)
    assert meta["n_test_pairs"] == 2 and meta["n_anchor_tasks"] == 2
    for f in folds:
        hs.assert_no_leakage(f)
        assert not f.query.task_id.isin(meta["anchor_tasks"]).any()
        new = f.train.merge(f.query[hs.KEYS], on=hs.KEYS)
        assert new.empty if f.k0 == 0 else (new.K_total == 2).all()


def test_temporal_split_orders_by_time_and_excludes_unseen():
    cells, trials = _toy_panel()
    tg = hs.build_target_cells(trials)
    fold, meta = hs.temporal_fold(cells, tg, train_frac=0.7)
    assert meta["n_train_pairs"] == 5
    tr_pairs = set(zip(fold.train.model_id, fold.train.harness_id))
    te_pairs = set(zip(fold.query.model_id, fold.query.harness_id))
    assert not tr_pairs & te_pairs
    hs.assert_no_leakage(fold)


# ---------------------------------------------------------------------------
# cost_allocator.py
# ---------------------------------------------------------------------------


def _tp(seed=0, n=89):
    rng = np.random.default_rng(seed)
    return ca.TaskParams(s=rng.uniform(0.85, 1, n), mu=1 / (1 + np.exp(-rng.normal(0, 2.5, n))),
                         rho=rng.uniform(0.3, 0.8, n), c_ok=rng.lognormal(-1, 1, n), c_abort=rng.lognormal(-2, 1, n))


def test_shift_hits_delta_and_power_matches_monte_carlo():
    tp = _tp()
    sh = ca.shift_for_delta(tp, 0.05)
    q = ca._beta_nodes(tp.mu, tp.rho)
    gain = np.mean(tp.s[:, None] * (ca._shifted(q, sh) - q))
    assert gain == pytest.approx(0.05, abs=1e-8)
    for retry in (False, True):
        idx = np.arange(tp.n)
        an = ca.design_power(tp, idx, 3, retry, sh)["power"]
        mc = ca.simulate_power(tp, idx, 3, retry, sh, n_sim=3000, seed=1)
        assert abs(an - mc) < 0.04


def test_random_design_and_interaction_match_monte_carlo():
    tp = _tp(2)
    for sx in (0.0, 0.8):
        sh = ca.shift_for_delta(tp, 0.05, sx)
        eff = ca._task_moments(tp.s, tp.mu, tp.rho, sh, False, sx)[0]
        assert eff.mean() == pytest.approx(0.05, abs=1e-6)
        an = ca.design_power_random(tp, 60, 3, False, sh, sigma_xi=sx)["power"]
        mc = ca.simulate_power(tp, np.arange(60), 3, False, sh, n_sim=3000, seed=2, sigma_xi=sx, design="random")
        assert abs(an - mc) < 0.05
        idx = np.arange(40)
        an_t = ca.design_power(tp, idx, 4, False, sh, sigma_xi=sx)["power"]
        mc_t = ca.simulate_power(tp, idx, 4, False, sh, n_sim=3000, seed=3, sigma_xi=sx, design="targeted")
        assert abs(an_t - mc_t) < 0.05


def test_interaction_lowers_power():
    tp = _tp(4)
    sh0 = ca.shift_for_delta(tp, 0.05, 0.0)
    sh1 = ca.shift_for_delta(tp, 0.05, 1.0)
    p0 = ca.design_power_random(tp, tp.n, 5, False, sh0, sigma_xi=0.0)["power"]
    p1 = ca.design_power_random(tp, tp.n, 5, False, sh1, sigma_xi=1.0)["power"]
    assert p1 < p0


def test_optimizer_returns_cheapest_feasible_design():
    tp = _tp(1)
    res = ca.optimize_design(tp, delta=0.05, target_power=0.8)
    assert res["best"]["power"] >= 0.8
    assert all(d["cost_usd"] >= res["best"]["cost_usd"] - 1e-9 for d in res["frontier"])


def test_mixed_group_rate_equals_wedge():
    rng = np.random.default_rng(5)
    mu, rho, g = 0.4, 0.3, 5
    phi = (1 - rho) / rho
    p = rng.beta(mu * phi, (1 - mu) * phi, 400_000)
    s = rng.binomial(g, p)
    realized = ca.mixed_group_rate(s, np.full(len(s), g)).mean()
    wedge = (1 - np.mean((1 - p) ** g)) - np.mean(p**g)
    assert realized == pytest.approx(wedge, abs=3e-3)


def test_ndzomga_filter_bounds():
    m = ca.ndzomga_filter(np.array([0.29, 0.3, 0.5, 0.7, 0.71, np.nan]))
    assert m.tolist() == [False, True, True, True, False, False]


# ---------------------------------------------------------------------------
# Post hoc additions (posthoc_revision.py and its helpers)
# ---------------------------------------------------------------------------


def test_holm_and_bonferroni_known_values():
    p = np.array([0.01, 0.04, 0.03, 0.005])
    assert mt.holm_adjust(p) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert mt.bonferroni_adjust(p) == pytest.approx([0.04, 0.16, 0.12, 0.02])
    assert np.all(mt.holm_adjust(p) <= mt.bonferroni_adjust(p) + 1e-12)
    assert mt.holm_adjust(np.array([0.6, 0.9])).tolist() == [1.0, 1.0]


def test_bootstrap_p_values_are_symmetric():
    rng = np.random.default_rng(0)
    d = rng.normal(0.3, 1.0, 5000)
    a, b = mt.bootstrap_p_values(d), mt.bootstrap_p_values(-d)
    assert a["p_one_sided_a_better"] == pytest.approx(b["p_one_sided_b_better"])
    assert a["p_two_sided"] == pytest.approx(b["p_two_sided"])
    assert a["p_two_sided"] == pytest.approx(2 * min(a["p_one_sided_a_better"], a["p_one_sided_b_better"]))


def test_symmetric_test_uses_one_rule_both_ways_and_matches_preregistered_draws():
    rng = np.random.default_rng(1)
    tasks = np.repeat(np.arange(40), 12)
    pairs = np.tile(np.arange(12), 40)
    y = rng.binomial(1, 0.5, size=len(tasks)).astype(float)
    good = np.clip(y * 0.6 + 0.2 + rng.normal(0, 0.05, len(y)), 0, 1)
    bad = np.full(len(y), 0.5)
    ab = mt.symmetric_paired_test(good, bad, y, tasks, pairs, n_boot=800, seed=3)
    ba = mt.symmetric_paired_test(bad, good, y, tasks, pairs, n_boot=800, seed=3)
    assert ab["verdict"] == "a_better" and ba["verdict"] == "b_better"
    assert ab["p_two_sided"] == pytest.approx(ba["p_two_sided"])
    assert ab["ci_low"] == pytest.approx(-ba["ci_high"])
    pre = mt.paired_twoway_bootstrap_rmse(good, bad, y, tasks, pairs, n_boot=800, seed=3)
    assert ab["p_one_sided_a_better"] == pytest.approx(pre.p_value)
    same = mt.symmetric_paired_test(bad, bad, y, tasks, pairs, n_boot=200, seed=3)
    assert same["verdict"] == "no_significant_difference" and same["p_two_sided"] == 1.0


def test_design_power_population_options():
    tp = _tp(6)
    sh = ca.shift_for_delta(tp, 0.05, 0.4)
    pw = {pop: ca.design_power_random(tp, tp.n, 5, False, sh, sigma_xi=0.4, population=pop)
          for pop in ("finite", "finite_fixed_cells", "infinite")}
    assert pw["finite"] == ca.design_power_random(tp, tp.n, 5, False, sh, sigma_xi=0.4)  # default unchanged
    assert pw["finite_fixed_cells"]["sd"] < pw["finite"]["sd"] < pw["infinite"]["sd"]
    eff, var_g, n_alt, _ = ca._task_moments(tp.s, tp.mu, tp.rho, sh, False, 0.4)
    assert pw["finite_fixed_cells"]["sd"] == pytest.approx(np.sqrt(n_alt.mean() / 5 / tp.n))
    assert pw["infinite"]["sd"] == pytest.approx(pw["infinite"]["se_null"])
    with pytest.raises(ValueError):
        ca.design_power_random(tp, tp.n, 5, False, sh, population="bogus")


def test_empirical_ab_task_sampling_options():
    rng = np.random.default_rng(7)
    n_t = 30
    pa = rng.uniform(0.1, 0.9, n_t)
    ya = rng.binomial(1, pa[:, None], (n_t, 5)).astype(float)
    yb = rng.binomial(1, np.clip(pa[:, None] + 0.2, 0, 1), (n_t, 5)).astype(float)
    ca_, cb_ = rng.uniform(0.1, 1, n_t), rng.uniform(0.1, 1, n_t)
    designs = [(10, 2), (n_t, 3)]
    dflt = ca.empirical_ab_power(ya, yb, ca_, cb_, designs, n_rep=50, seed=4)
    wr = ca.empirical_ab_power(ya, yb, ca_, cb_, designs, n_rep=50, seed=4, task_sampling="with_replacement")
    assert dflt == wr  # default keeps the pre-registered RNG stream
    wo = ca.empirical_ab_power(ya, yb, ca_, cb_, designs, n_rep=50, seed=4, task_sampling="without_replacement")
    full = next(e for e in wo if e["n_tasks"] == n_t)
    assert full["cost_usd"] == pytest.approx(3 * (ca_ + cb_).sum())  # every replicate uses all tasks once
    with pytest.raises(ValueError):
        ca.empirical_ab_power(ya, yb, ca_, cb_, designs, n_rep=5, task_sampling="bogus")


def _near_zero_unit(seed=0):
    """Stratum 0 mimics pythia-70m: p = 0 or 1e-4 / 2e-4. Stratum 1 is ordinary."""
    rng = np.random.default_rng(seed)
    p = np.concatenate([np.zeros(30), [1e-4, 2e-4], rng.uniform(0.05, 0.5, 32)])
    strata = np.repeat([0, 1], 32)
    return p, strata


def test_loglinear_grid_shape():
    g = sb.make_grid(801, "loglinear", log_min=1e-9, n_log=100)
    assert g[0] == 0.0 and g[-1] == 1.0 and np.all(np.diff(g) > 0)
    assert g[1] <= 1e-8 and 1 - g[-2] <= 1e-8
    assert np.array_equal(sb.make_grid(801), np.linspace(0, 1, 801))
    lin = np.linspace(0, 1, 401)
    rng = np.random.default_rng(2)
    counts = rng.binomial(4, rng.beta(0.5, 0.5, 120))
    a, b = sb.pooled_bounds(counts, 4, 64, 0.05, 401), sb.pooled_bounds(counts, 4, 64, 0.05, lin)
    assert (a.lower, a.upper) == pytest.approx((b.lower, b.upper))


def test_loglinear_grid_restores_nesting_for_near_zero_unit():
    p, strata = _near_zero_unit()
    grid = sb.make_grid(801, "loglinear", n_log=200)
    pooled = sb.identified_interval(p, 4, 64, None, grid, add_support=True, lp_tol=1e-10)
    strat = sb.identified_interval(p, 4, 64, strata, grid, add_support=True, lp_tol=1e-10)
    assert pooled.feasible and strat.feasible
    assert strat.lower >= pooled.lower - 1e-6 and strat.upper <= pooled.upper + 1e-6
    truth = np.mean(1 - (1 - p) ** 64)
    assert strat.lower - 1e-6 <= truth <= strat.upper + 1e-6
    # The pre-registered linear grid has no point in (0, 0.00125): a stratum
    # made of p = 0 and p = 1e-4 problems cannot reproduce its count law.
    lin = sb.identified_interval(p, 4, 64, strata, 801)
    assert not lin.feasible


def test_closest_to_half_selector():
    from src.eval import posthoc_revision as ph

    m = ph.closest_to_half_mask(np.array([0.1, 0.45, 0.9, 0.52, 0.5]), 2)
    assert m.tolist() == [False, False, False, True, True]


# ---------------------------------------------------------------------------
# Gates 3A-3C (need outputs/phase3 from the real data)
# ---------------------------------------------------------------------------


def _load(name):
    p = OUT / name
    if not p.exists():
        pytest.skip(f"{p} not found; run python -m src.eval.run_phase3 first")
    return json.loads(p.read_text())


def test_outputs_not_quick_mode():
    g = _load("phase3_gates.json")
    assert g["quick_mode"] is False


def test_gate3a_holdout_accuracy():
    g = _load("gate3a_holdout.json")
    t = _load("holdout_rmse_tables.json")
    assert {"lopo_k0=0", "lopo_k0=2", "temporal_anchor_k0=0", "temporal_anchor_k0=2"} <= set(t)
    for key in t:
        for subset in ("full", "cost_logged"):
            assert t[key][subset]["_meta"]["n_cells"] > 0, (key, subset)
            for metric in ("pass_pow_k", "wedge"):
                for e in t[key][subset][metric].values():
                    if "rmse" in e:
                        assert math.isfinite(e["rmse"])
    rows = {k: v for k, v in g.items() if k.startswith("lopo") and "|full|" in k}
    assert rows, "no LOPO gate rows"
    failed = {k: v for k, v in rows.items() if not v["pass"]}
    assert not failed, f"Gate 3A failed rows: {failed}"


def test_gate3b_dollar_efficiency():
    g = _load("phase3_gates.json")["gate3b"]
    c = _load("cost_allocator_ab.json")
    assert c["param_source"].startswith("lopo_k0=2"), c["param_source"]
    for name, mc in c["mc_power_check"].items():
        assert abs(mc["analytic_best"] - mc["mc_best"]) < 0.05, name
        assert abs(mc["analytic_89x5"] - mc["mc_89x5"]) < 0.05, name
    assert g["pass"], f"Gate 3B failed: {g}"


def test_gate3c_stratified_bounds():
    b = _load("stratified_bounds.json")
    g = b["gate3c"]
    fs = b["finite_sample"]
    assert fs["pooled_coverage"] >= 0.95 and fs["strat_coverage"] >= 0.95
    assert g["identification_pass"], g
    if not g["finite_sample_pass"]:
        pytest.xfail(
            "Gate 3C finite-sample criterion not met: width reduction "
            f"{g['finite_sample_width_reduction']:.3f} < 0.20 at coverage {g['finite_sample_strat_coverage']:.3f}. "
            "Reported as a negative result in the paper."
        )


# ---------------------------------------------------------------------------
# Post hoc outputs (posthoc_*.json from src.eval.posthoc_revision)
# ---------------------------------------------------------------------------


def test_posthoc_significance_reproduces_gate3a_and_is_symmetric():
    s = _load("posthoc_significance.json")
    assert s["status"].startswith("post hoc")
    g = s["gate3a_family"]
    assert g["reproduces_gate3a_holdout_json"]["max_abs_p_diff"] == 0.0
    assert len(g["rows"]) == 8
    one = g["one_sided_task_x_pair"]
    assert one["n_pass_holm"] <= one["n_pass_raw"] and one["n_pass_bonferroni"] <= one["n_pass_holm"]
    blocks = {v["block"] for v in s["comparisons"].values()}
    assert blocks == {"lopo_k0=0", "lopo_k0=2", "temporal_anchor_k0=0", "temporal_anchor_k0=2"}
    for e in s["comparisons"].values():
        for c in ("task_x_pair", "task_x_model"):
            lo, hi = e[c]["ci95"]
            v = e[c]["verdict"]
            assert (v == "hurdle_better") == (hi < 0) and (v == "baseline_better") == (lo > 0)


def test_posthoc_rlvr_uses_matched_fresh_wedge():
    r = _load("posthoc_rlvr.json")
    chk = r["lopo_k0=2"]["refit_check"]
    assert chk["max_abs_wedge_raw_total5_minus_shipped"] < 1e-9  # the refit reproduces the shipped fits
    assert chk["max_abs_p1_raw_fresh_minus_shipped"] < 1e-9
    for k0 in ("lopo_k0=0", "lopo_k0=2"):
        rates = r[k0]["mean_mixed_rate_raw"]
        for b in ("TwoPLIRT", "BinarizedBackboneScaffoldIRT", "ClampedBetaIRT", "HierarchicalBinomialGLMM"):
            assert f"closest50_p1_{b}" in rates
        assert {"wedge_sem_hurdle", "wedge_raw_hurdle", "closest50_p1_HurdleBBIRT"} <= set(rates)
        assert r[k0]["mean_mixed_rate_semantic"].keys() == rates.keys()


def test_posthoc_ab_estimand_reproduces_shipped_and_reports_matched():
    a = _load("posthoc_ab_estimand.json")
    rep = a["reproduces_shipped_calibration"]
    assert rep["posthoc_mean_signed_error"] == pytest.approx(rep["shipped_mean_signed_error"], abs=1e-12)
    for name in ("matched_fixed_benchmark", "matched_superpopulation"):
        assert a["configs"][name]["matched"] and a["configs"][name]["n_points"] > 0


def test_posthoc_bounds_fix_restores_nesting():
    b = _load("posthoc_bounds_fix.json")
    ide = b["identification_exact"]
    assert ide["shipped_linear_801"]["max_nesting_violation"] > 0.1  # the bug
    fixed = ide[b["primary"]]
    assert fixed["n_units_infeasible"] == 0
    assert fixed["max_nesting_violation"] < 1e-6
    assert fixed["width_reduction_frac"] >= ide["shipped_linear_801"]["width_reduction_frac"]
