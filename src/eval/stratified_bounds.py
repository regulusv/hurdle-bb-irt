"""Truncated Hausdorff moment bounds for extrapolated Pass@k.

Setting (Singh and Singh, arXiv:2609.09245): each problem i has a latent success
probability p_i ~ F, and we observe c_i successes in n rollouts. Fixed-n counts
identify only the first n moments of F (equivalently the count law
q_c = E[C(n, c) p^c (1 - p)^(n - c)], c = 0..n). So Pass@k = 1 - E[(1 - p)^k]
for k > n is only partially identified. The sharp identified interval is the
min / max of this linear functional over all F on [0, 1] that reproduce the
count law. We solve it as a linear program over a fine grid on [0, 1] with
`scipy.optimize.linprog` (HiGHS).

Finite-sample version (applied identically to pooled and stratified bounds):
the empirical count frequencies q_hat_c are multinomial, so we constrain each
q_c to its Clopper-Pearson interval with a Bonferroni split over the n + 1
categories (and over strata). The band never collapses to zero width, even
when every problem in a stratum returns 0/n.

Our contribution (IRT-stratified bounds): split problems into strata by an IRT
difficulty b_i that is estimated only from OTHER models' rollouts, solve the LP
inside every stratum, and recombine with stratum weights. With exact count laws
the stratified identified set is a subset of the pooled one, because the
stratum count laws imply the pooled count law.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.special import comb, expit, gammaln
from scipy.stats import beta as beta_dist

DEFAULT_GRID = 801


def _log_comb(n, k):
    n = np.asarray(n, dtype=float)
    k = np.asarray(k, dtype=float)
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


def true_pass_at_k_from_full(n_full: np.ndarray, c_full: np.ndarray, k: int) -> np.ndarray:
    """Per-problem unbiased Pass@k from the full rollout pool (needs n_full >= k)."""
    n_full = np.asarray(n_full, dtype=float)
    c_full = np.asarray(c_full, dtype=float)
    out = np.ones_like(n_full)
    ok = (n_full - c_full) >= k
    out[ok] = 1.0 - np.exp(_log_comb(n_full[ok] - c_full[ok], k) - _log_comb(n_full[ok], k))
    return out


@dataclass
class BoundResult:
    lower: float
    upper: float
    feasible: bool

    @property
    def width(self) -> float:
        return self.upper - self.lower


def make_grid(grid_size: int, spacing: str = "linear", log_min: float = 1e-9, n_log: Optional[int] = None) -> np.ndarray:
    """Support grid on [0, 1] for the LP.

    spacing="linear" (pre-registered): np.linspace(0, 1, grid_size).
    spacing="loglinear" (post hoc): the linear grid plus geometric points in
    [log_min, 0.5] and their mirror images 1 - x. With linear spacing the
    first interior point is 1 / (grid_size - 1), so units whose problems have
    tiny success rates (pythia-70m) cannot reproduce their count law and the
    LP falls back to a relaxed band or to [0, 1].
    """
    lin = np.linspace(0.0, 1.0, grid_size)
    if spacing == "linear":
        return lin
    if spacing != "loglinear":
        raise ValueError(spacing)
    n_log = n_log or max(50, grid_size // 4)
    geo = np.geomspace(log_min, 0.5, n_log)
    return np.unique(np.concatenate([lin, geo, 1.0 - geo]))


def _grid(grid_size) -> np.ndarray:
    """An int gives the linear grid; an array is used as the grid itself."""
    if np.ndim(grid_size) == 1:
        return np.asarray(grid_size, dtype=float)
    return np.linspace(0.0, 1.0, grid_size)


def count_law_matrix(n: int, grid: np.ndarray) -> np.ndarray:
    """Rows c = 0..n: Binomial(n, g) pmf at c for every grid point g."""
    return np.vstack(
        [comb(n, c) * grid**c * (1.0 - grid) ** (n - c) for c in range(n + 1)]
    )


def _solve(obj: np.ndarray, kw: Dict, n_vars: int, lp_tol: Optional[float] = None) -> Optional[BoundResult]:
    bounds = [(0.0, None)] * n_vars
    if lp_tol is not None:
        kw = dict(kw, options=dict(primal_feasibility_tolerance=lp_tol, dual_feasibility_tolerance=lp_tol))
    lo = linprog(obj, bounds=bounds, method="highs", **kw)
    hi = linprog(-obj, bounds=bounds, method="highs", **kw)
    if lp_tol is not None:
        # Post hoc path: at tight tolerances the default HiGHS choice can stop
        # with "numerical difficulties" (status 4); retry with interior point.
        if lo.status != 0:
            lo = linprog(obj, bounds=bounds, method="highs-ipm", **kw)
        if hi.status != 0:
            hi = linprog(-obj, bounds=bounds, method="highs-ipm", **kw)
    if lo.status != 0 or hi.status != 0:
        return None
    # Pass@k = 1 - E[(1-p)^k]: the max of E gives the lower Pass bound.
    return BoundResult(lower=float(1.0 + hi.fun), upper=float(1.0 - lo.fun), feasible=True)


def bounds_exact_count_law(q: np.ndarray, n: int, k: int, grid_size=DEFAULT_GRID,
                           support: Optional[np.ndarray] = None, lp_tol: Optional[float] = None) -> BoundResult:
    """Identified interval for Pass@k given the exact count law q_0..q_n.

    grid_size: int (linear grid) or an explicit grid array.
    support (post hoc): extra grid points, normally the per-problem rates that
    generated q. They make the equality LP exactly feasible. Without them, a
    count law on the boundary of the moment space (for example a stratum whose
    problems all have p = 0 or p = 1e-4) is feasible only within the solver
    tolerance, and the LP value can drift outside the sharp interval.
    lp_tol (post hoc): HiGHS primal and dual feasibility tolerance (default
    1e-7 when None).
    A grid LP is an inner approximation of the sharp interval, so extra grid
    points only widen it toward the sharp interval.
    """
    g = _grid(grid_size)
    if support is not None:
        g = np.unique(np.concatenate([g, np.clip(np.asarray(support, float), 0.0, 1.0)]))
    a = count_law_matrix(n, g)
    kw = dict(A_eq=a, b_eq=np.asarray(q, dtype=float))
    res = _solve((1.0 - g) ** k, kw, len(g), lp_tol)
    if res is None:
        # Numerical round-off: fall back to a 1e-9 band.
        return bounds_count_band(q - 1e-9, q + 1e-9, n, k, g)
    return res


def bounds_count_band(
    q_lo: np.ndarray, q_hi: np.ndarray, n: int, k: int, grid_size=DEFAULT_GRID
) -> BoundResult:
    """Pass@k interval over all F whose count law lies in [q_lo, q_hi]."""
    g = _grid(grid_size)
    a = count_law_matrix(n, g)
    kw = dict(
        A_ub=np.vstack([a, -a]),
        b_ub=np.concatenate([np.asarray(q_hi, float), -np.asarray(q_lo, float)]),
        A_eq=np.ones((1, len(g))),
        b_eq=[1.0],
    )
    res = _solve((1.0 - g) ** k, kw, len(g))
    if res is None:
        return BoundResult(0.0, 1.0, False)
    return res


def clopper_pearson_band(counts: np.ndarray, n: int, alpha: float) -> Tuple[np.ndarray, np.ndarray]:
    """Simultaneous (Bonferroni) Clopper-Pearson band for the count law."""
    counts = np.asarray(counts, dtype=int)
    i_count = len(counts)
    freq = np.bincount(counts, minlength=n + 1)[: n + 1]
    a = alpha / (n + 1)
    lo = np.where(freq > 0, beta_dist.ppf(a / 2, freq, i_count - freq + 1), 0.0)
    hi = np.where(freq < i_count, beta_dist.ppf(1 - a / 2, freq + 1, i_count - freq), 1.0)
    return np.nan_to_num(lo, nan=0.0), np.nan_to_num(hi, nan=1.0)


def exact_count_law(p: np.ndarray, n: int) -> np.ndarray:
    """Finite-population count law from per-problem true p_i."""
    p = np.asarray(p, dtype=float)
    return np.array([np.mean(comb(n, c) * p**c * (1 - p) ** (n - c)) for c in range(n + 1)])


def pooled_bounds(counts: np.ndarray, n: int, k: int, alpha: float = 0.05, grid_size: int = DEFAULT_GRID) -> BoundResult:
    """Unstratified arXiv:2609.09245-style finite-sample bounds (grid LP)."""
    lo, hi = clopper_pearson_band(counts, n, alpha)
    return bounds_count_band(lo, hi, n, k, grid_size)


def stratified_bounds(
    counts: np.ndarray,
    n: int,
    strata: np.ndarray,
    k: int,
    alpha: float = 0.05,
    grid_size: int = DEFAULT_GRID,
    joint: bool = True,
) -> Tuple[BoundResult, List[BoundResult]]:
    """IRT-stratified finite-sample bounds.

    joint=True (default) solves one LP over per-stratum mixing distributions
    F_1..F_S. It enforces every stratum's count-law band at level alpha/(2S)
    AND the pooled count-law band at level alpha/2 on the weighted mixture, so
    all bands hold simultaneously with probability >= 1 - alpha (Bonferroni).
    Because the pooled band is a constraint, the joint interval can never be
    wider than the pooled interval at level alpha/2.

    joint=False recombines independent per-stratum intervals at alpha/S.
    """
    counts = np.asarray(counts)
    strata = np.asarray(strata)
    labels = np.unique(strata)
    s_count = len(labels)
    weights = np.array([(strata == s).mean() for s in labels])
    if not joint:
        lo_tot = hi_tot = 0.0
        parts, feasible = [], True
        for s, w in zip(labels, weights):
            lo, hi = clopper_pearson_band(counts[strata == s], n, alpha / s_count)
            res = bounds_count_band(lo, hi, n, k, grid_size)
            parts.append(res)
            lo_tot += w * res.lower
            hi_tot += w * res.upper
            feasible &= res.feasible
        return BoundResult(lo_tot, hi_tot, feasible), parts

    g = _grid(grid_size)
    gs = len(g)
    a = count_law_matrix(n, g)  # (n+1, G)
    nv = s_count * gs
    obj = np.concatenate([w * (1.0 - g) ** k for w in weights])
    a_ub_rows, b_ub = [], []
    for si, s in enumerate(labels):
        lo, hi = clopper_pearson_band(counts[strata == s], n, alpha / (2 * s_count))
        block = np.zeros((n + 1, nv))
        block[:, si * gs:(si + 1) * gs] = a
        a_ub_rows += [block, -block]
        b_ub += [hi, -lo]
    plo, phi = clopper_pearson_band(counts, n, alpha / 2)
    pooled_block = np.hstack([w * a for w in weights])
    a_ub_rows += [pooled_block, -pooled_block]
    b_ub += [phi, -plo]
    a_eq = np.zeros((s_count, nv))
    for si in range(s_count):
        a_eq[si, si * gs:(si + 1) * gs] = 1.0
    kw = dict(A_ub=np.vstack(a_ub_rows), b_ub=np.concatenate(b_ub), A_eq=a_eq, b_eq=np.ones(s_count))
    res = _solve(obj, kw, nv)
    if res is None:
        return BoundResult(0.0, 1.0, False), []
    return res, []


def identified_interval(p: np.ndarray, n: int, k: int, strata: Optional[np.ndarray] = None, grid_size=DEFAULT_GRID,
                        add_support: bool = False, lp_tol: Optional[float] = None) -> BoundResult:
    """Identification-level interval (no sampling noise), pooled or stratified.

    feasible is False if any LP (after its band fallback) was infeasible; that
    stratum then contributes the uninformative [0, 1]. add_support=True (post
    hoc) adds the problems' own rates to the grid, which makes every LP
    feasible. lp_tol: see bounds_exact_count_law.
    """
    p = np.asarray(p, dtype=float)
    if strata is None:
        return bounds_exact_count_law(exact_count_law(p, n), n, k, grid_size, p if add_support else None, lp_tol)
    lo_tot = hi_tot = 0.0
    feasible = True
    for s in np.unique(strata):
        idx = strata == s
        r = bounds_exact_count_law(exact_count_law(p[idx], n), n, k, grid_size, p[idx] if add_support else None,
                                   lp_tol)
        lo_tot += idx.mean() * r.lower
        hi_tot += idx.mean() * r.upper
        feasible &= r.feasible
    return BoundResult(lo_tot, hi_tot, bool(feasible))


def fit_binomial_rasch(counts: np.ndarray, n_trials: np.ndarray, l2: float = 0.01) -> Tuple[np.ndarray, np.ndarray]:
    """MAP binomial Rasch fit. counts, n_trials are (M, I) arrays.

    logit p_mi = theta_m - b_i. Returns (theta, b) with mean(theta) = 0.
    """
    counts = np.asarray(counts, dtype=float)
    n_trials = np.asarray(n_trials, dtype=float)
    m_count, i_count = counts.shape

    def nll(x):
        th, b = x[:m_count], x[m_count:]
        eta = th[:, None] - b[None, :]
        # log-sigmoid forms are stable for large |eta|.
        ll = counts * -np.logaddexp(0, -eta) + (n_trials - counts) * -np.logaddexp(0, eta)
        p = expit(eta)
        resid = counts - n_trials * p
        val = -ll.sum() + 0.5 * l2 * (th @ th + b @ b)
        return val, np.concatenate([-resid.sum(axis=1) + l2 * th, resid.sum(axis=0) + l2 * b])

    res = minimize(nll, np.zeros(m_count + i_count), jac=True, method="L-BFGS-B")
    th, b = res.x[:m_count], res.x[m_count:]
    return th - th.mean(), b - th.mean()


def difficulty_strata(b: np.ndarray, n_strata: int = 4) -> np.ndarray:
    """Quantile strata of difficulty b (0 = easiest), ties broken by index."""
    order = np.argsort(np.asarray(b, dtype=float), kind="mergesort")
    strata = np.empty(len(order), dtype=int)
    for s, chunk in enumerate(np.array_split(order, n_strata)):
        strata[chunk] = s
    return strata


def subsample_counts(rng: np.random.Generator, n_full: np.ndarray, c_full: np.ndarray, n: int) -> np.ndarray:
    """Draw n rollouts without replacement from each problem's full pool."""
    return rng.hypergeometric(
        np.asarray(c_full, dtype=np.int64), np.asarray(n_full - c_full, dtype=np.int64), n
    )


def _bound_job(args):
    """One (replicate, model) bound computation; module-level for pickling."""
    rep, mi, sub, n, k, alpha, grid_size, n_strata = args
    others = [j for j in range(sub.shape[0]) if j != mi]
    _, b = fit_binomial_rasch(sub[others], np.full_like(sub[others], n))
    st = difficulty_strata(b, n_strata)
    pb = pooled_bounds(sub[mi], n, k, alpha, grid_size)
    sbr, _ = stratified_bounds(sub[mi], n, st, k, alpha, grid_size)
    return pb, sbr


def run_bound_experiment(
    table,
    n: int = 4,
    k: int = 64,
    n_reps: int = 100,
    n_strata: int = 4,
    alpha: float = 0.05,
    seed: int = 0,
    grid_size: int = DEFAULT_GRID,
    group_col: Optional[str] = None,
    workers: int = 0,
) -> Dict:
    """Coverage / width study of pooled vs IRT-stratified Pass@k bounds.

    table columns: model_id, task_id, K_total, S_pass (+ optional group_col
    such as a dataset name; models are then (group, model) units and the Rasch
    stratifier is fit within the group). For each replicate we draw n rollouts
    per (model, problem). The difficulty b_i used to stratify model m comes from
    a Rasch fit on the OTHER models' subsampled counts only
    (leave-one-model-out), so the target model's rollouts never select its own
    strata. Truth = mean over problems of the unbiased Pass@k on the full pool.
    """
    import pandas as pd

    df = table.copy()
    if group_col is None:
        df["_group"] = "all"
        group_col = "_group"
    rng = np.random.default_rng(seed)
    records, exact = [], {}
    units_meta = []
    for grp, gdf in sorted(df.groupby(group_col), key=lambda x: str(x[0])):
        models = sorted(gdf["model_id"].unique())
        if len(models) < 2:
            continue
        tasks = sorted(set.intersection(*[set(gdf[gdf.model_id == m].task_id) for m in models]))
        gdf = gdf[gdf.task_id.isin(tasks)]
        piv_n = gdf.pivot_table(index="model_id", columns="task_id", values="K_total", aggfunc="sum").loc[models, tasks].to_numpy(np.int64)
        piv_c = gdf.pivot_table(index="model_id", columns="task_id", values="S_pass", aggfunc="sum").loc[models, tasks].to_numpy(np.int64)
        if np.any(piv_n < max(k, n)):
            raise ValueError(f"group {grp}: every (model, problem) needs >= k rollouts")
        truth = np.array([true_pass_at_k_from_full(piv_n[m], piv_c[m], k).mean() for m in range(len(models))])
        p_full = piv_c / piv_n
        nn = np.full_like(piv_n, n)
        for mi, m in enumerate(models):
            others = [j for j in range(len(models)) if j != mi]
            _, b_full = fit_binomial_rasch(piv_c[others], piv_n[others])
            st_full = difficulty_strata(b_full, n_strata)
            pb = identified_interval(p_full[mi], n, k, None, grid_size)
            sb = identified_interval(p_full[mi], n, k, st_full, grid_size)
            exact[f"{grp}/{m}"] = {
                "truth": float(truth[mi]),
                "pooled_lower": pb.lower, "pooled_upper": pb.upper, "pooled_width": pb.width,
                "strat_lower": sb.lower, "strat_upper": sb.upper, "strat_width": sb.width,
            }
            units_meta.append({"group": str(grp), "model_id": m, "n_problems": len(tasks), "truth_pass_at_k": float(truth[mi])})
        subs = [np.vstack([subsample_counts(rng, piv_n[m], piv_c[m], n) for m in range(len(models))])
                for _ in range(n_reps)]
        jobs = [(rep, mi, subs[rep], n, k, alpha, grid_size, n_strata) for rep in range(n_reps) for mi in range(len(models))]
        if workers and workers > 1:
            from concurrent.futures import ProcessPoolExecutor

            with ProcessPoolExecutor(max_workers=workers) as ex:
                results = list(ex.map(_bound_job, jobs, chunksize=4))
        else:
            results = [_bound_job(j) for j in jobs]
        for (rep, mi, *_), (pb, sbr) in zip(jobs, results):
            t = truth[mi]
            records.append({
                "rep": rep, "unit": f"{grp}/{models[mi]}", "truth": float(t),
                "pooled_lower": pb.lower, "pooled_upper": pb.upper, "pooled_width": pb.width,
                "pooled_cover": bool(pb.lower - 1e-9 <= t <= pb.upper + 1e-9), "pooled_feasible": pb.feasible,
                "strat_lower": sbr.lower, "strat_upper": sbr.upper, "strat_width": sbr.width,
                "strat_cover": bool(sbr.lower - 1e-9 <= t <= sbr.upper + 1e-9), "strat_feasible": sbr.feasible,
            })
    rec = pd.DataFrame(records)
    per_unit = rec.groupby("unit")[["pooled_width", "strat_width", "pooled_cover", "strat_cover"]].mean().reset_index().to_dict(orient="records")
    pw, sw = float(rec.pooled_width.mean()), float(rec.strat_width.mean())
    ex_pw = float(np.mean([v["pooled_width"] for v in exact.values()]))
    ex_sw = float(np.mean([v["strat_width"] for v in exact.values()]))
    return {
        "config": {
            "n_rollouts_observed": n, "k_target": k, "n_reps": n_reps, "n_strata": n_strata,
            "alpha": alpha, "grid_size": grid_size, "seed": seed,
            "band": "Bonferroni Clopper-Pearson on the count law (per stratum alpha/S)",
            "stratifier": "leave-one-model-out binomial Rasch b_i on subsampled counts",
            "units": units_meta,
        },
        "finite_sample": {
            "pooled_mean_width": pw, "strat_mean_width": sw,
            "width_reduction_frac": float(1.0 - sw / pw) if pw > 0 else 0.0,
            "pooled_coverage": float(rec.pooled_cover.mean()), "strat_coverage": float(rec.strat_cover.mean()),
            "pooled_infeasible_frac": float((~rec.pooled_feasible).mean()),
            "strat_infeasible_frac": float((~rec.strat_feasible).mean()),
            "n_unit_reps": int(len(rec)),
            "per_unit": per_unit,
        },
        "identification_exact": {
            "pooled_mean_width": ex_pw, "strat_mean_width": ex_sw,
            "width_reduction_frac": float(1.0 - ex_sw / ex_pw) if ex_pw > 0 else 0.0,
            "per_unit": exact,
        },
    }
