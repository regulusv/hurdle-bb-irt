"""Phase 3 evaluation metrics.

All metrics operate on cell-level arrays (one entry per held-out
(model, harness, task) cell). Paired comparisons between two predictors use a
task-cluster bootstrap: tasks are resampled with replacement and every cell of
a resampled task enters the replicate, so within-task correlation across pairs
is preserved.

Unbiased per-cell targets follow Chen et al. (2021) for Pass@k and the
hypergeometric analogue for Pass^k:

    Pass@k_hat = 1 - C(n - c, k) / C(n, k)
    Pass^k_hat = C(c, k) / C(n, k)

which are defined when n >= k.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np
from scipy.special import gammaln
from scipy.stats import kendalltau


def _log_comb(n, k):
    n = np.asarray(n, dtype=float)
    k = np.asarray(k, dtype=float)
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


def unbiased_pass_at_k(n, c, k: int) -> np.ndarray:
    """Unbiased Pass@k estimate per cell (Chen et al., 2021)."""
    n = np.asarray(n, dtype=float)
    c = np.asarray(c, dtype=float)
    if np.any(n < k):
        raise ValueError("unbiased_pass_at_k requires n >= k for every cell")
    out = np.ones_like(n)
    ok = (n - c) >= k
    out[ok] = 1.0 - np.exp(_log_comb(n[ok] - c[ok], k) - _log_comb(n[ok], k))
    return out


def unbiased_pass_pow_k(n, c, k: int) -> np.ndarray:
    """Unbiased Pass^k estimate per cell (probability all k draws pass)."""
    n = np.asarray(n, dtype=float)
    c = np.asarray(c, dtype=float)
    if np.any(n < k):
        raise ValueError("unbiased_pass_pow_k requires n >= k for every cell")
    out = np.zeros_like(n)
    ok = c >= k
    out[ok] = np.exp(_log_comb(c[ok], k) - _log_comb(n[ok], k))
    return out


def rmse(pred, target) -> float:
    pred = np.asarray(pred, dtype=float)
    target = np.asarray(target, dtype=float)
    return float(np.sqrt(np.mean((pred - target) ** 2)))


def kendall_tau(a, b) -> float:
    tau, _ = kendalltau(np.asarray(a), np.asarray(b))
    return float(tau)


@dataclass
class PairedBootstrapResult:
    rmse_a: float
    rmse_b: float
    diff: float  # rmse_a - rmse_b (negative => A better)
    ci_low: float
    ci_high: float
    p_value: float  # one-sided H0: rmse_a >= rmse_b
    n_boot: int
    n_clusters: int

    def as_dict(self) -> Dict[str, float]:
        return {
            "rmse_a": self.rmse_a,
            "rmse_b": self.rmse_b,
            "diff_a_minus_b": self.diff,
            "ci95_low": self.ci_low,
            "ci95_high": self.ci_high,
            "p_value_one_sided": self.p_value,
            "n_boot": self.n_boot,
            "n_task_clusters": self.n_clusters,
        }


def _cluster_index(clusters):
    clusters = np.asarray(clusters)
    uniq, inv = np.unique(clusters, return_inverse=True)
    return uniq, inv


def paired_cluster_bootstrap_rmse(
    pred_a,
    pred_b,
    target,
    clusters,
    n_boot: int = 1000,
    seed: int = 0,
) -> PairedBootstrapResult:
    """Paired task-cluster bootstrap for RMSE(A) - RMSE(B).

    The p-value is the one-sided bootstrap probability that A is not better,
    computed as (1 + #{diff_b >= 0}) / (1 + n_boot) so that it is never 0.
    """
    pred_a = np.asarray(pred_a, dtype=float)
    pred_b = np.asarray(pred_b, dtype=float)
    target = np.asarray(target, dtype=float)
    uniq, inv = _cluster_index(clusters)
    n_c = len(uniq)
    # Per-cluster sums of squared errors and counts.
    se_a = np.bincount(inv, weights=(pred_a - target) ** 2, minlength=n_c)
    se_b = np.bincount(inv, weights=(pred_b - target) ** 2, minlength=n_c)
    cnt = np.bincount(inv, minlength=n_c).astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_c, size=(n_boot, n_c))
    w = np.zeros((n_boot, n_c))
    for b in range(n_boot):
        w[b] = np.bincount(draws[b], minlength=n_c)
    tot = w @ cnt
    ra = np.sqrt((w @ se_a) / tot)
    rb = np.sqrt((w @ se_b) / tot)
    d = ra - rb
    point_a = float(np.sqrt(se_a.sum() / cnt.sum()))
    point_b = float(np.sqrt(se_b.sum() / cnt.sum()))
    p = float((1 + np.sum(d >= 0)) / (1 + n_boot))
    return PairedBootstrapResult(
        rmse_a=point_a,
        rmse_b=point_b,
        diff=point_a - point_b,
        ci_low=float(np.quantile(d, 0.025)),
        ci_high=float(np.quantile(d, 0.975)),
        p_value=p,
        n_boot=n_boot,
        n_clusters=n_c,
    )


def cluster_bootstrap_ci(values_fn, clusters, n_boot: int = 1000, seed: int = 0):
    """Generic task-cluster bootstrap CI for a statistic of cell indices.

    values_fn(idx) must return a float given an integer index array.
    """
    uniq, inv = _cluster_index(clusters)
    members = [np.flatnonzero(inv == j) for j in range(len(uniq))]
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        idx = np.concatenate([members[j] for j in pick])
        stats[b] = values_fn(idx)
    return float(np.quantile(stats, 0.025)), float(np.quantile(stats, 0.975))


def rmse_cluster_ci(pred, target, clusters, n_boot: int = 1000, seed: int = 0):
    """Task-cluster bootstrap 95% CI for a single RMSE (vectorized)."""
    pred = np.asarray(pred, dtype=float)
    target = np.asarray(target, dtype=float)
    uniq, inv = _cluster_index(clusters)
    n_c = len(uniq)
    se = np.bincount(inv, weights=(pred - target) ** 2, minlength=n_c)
    cnt = np.bincount(inv, minlength=n_c).astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_c, size=(n_boot, n_c))
    w = np.stack([np.bincount(d, minlength=n_c) for d in draws])
    r = np.sqrt((w @ se) / (w @ cnt))
    return float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))


def wedge(pass_at_k, pass_pow_k):
    """Dispersion wedge W_k = Pass@k - Pass^k."""
    return np.asarray(pass_at_k, dtype=float) - np.asarray(pass_pow_k, dtype=float)


_TWOWAY_CACHE: Dict = {}


def _twoway_weights(clusters, clusters2, n_boot, seed):
    """Pigeonhole (two-way) bootstrap weights: rows and columns resampled
    independently (Owen, 2007). Returns (inv1, inv2, W1, W2). Cached per
    cluster layout, so every comparison on the same cells uses the same draws."""
    _, inv1 = _cluster_index(clusters)
    _, inv2 = _cluster_index(clusters2)
    key = (inv1.tobytes(), inv2.tobytes(), n_boot, seed)
    if key in _TWOWAY_CACHE:
        return _TWOWAY_CACHE[key]
    n1, n2 = inv1.max() + 1, inv2.max() + 1
    rng = np.random.default_rng(seed)
    d1 = rng.integers(0, n1, size=(n_boot, n1))
    d2 = rng.integers(0, n2, size=(n_boot, n2))
    w1 = np.stack([np.bincount(d, minlength=n1) for d in d1]).astype(float)
    w2 = np.stack([np.bincount(d, minlength=n2) for d in d2]).astype(float)
    _TWOWAY_CACHE.clear()
    _TWOWAY_CACHE[key] = (inv1, inv2, w1, w2)
    return inv1, inv2, w1, w2


def _twoway_sum(values, inv1, inv2, w1, w2):
    mat = np.zeros((w1.shape[1], w2.shape[1]))
    np.add.at(mat, (inv1, inv2), values)
    return ((w1 @ mat) * w2).sum(axis=1)


def paired_twoway_bootstrap_rmse(pred_a, pred_b, target, clusters, clusters2, n_boot=1000, seed=0):
    """Paired bootstrap of RMSE(A) - RMSE(B) with two-way (task x pair) clustering.

    Cells of one held-out pair share its pair effects, and cells of one task
    share the task effects, so both are resampled. The p-value is one-sided
    (H0: A is not better): (1 + #{diff* >= 0}) / (1 + n_boot).
    """
    pred_a = np.asarray(pred_a, float)
    pred_b = np.asarray(pred_b, float)
    target = np.asarray(target, float)
    inv1, inv2, w1, w2 = _twoway_weights(clusters, clusters2, n_boot, seed)
    cnt = _twoway_sum(np.ones_like(target), inv1, inv2, w1, w2)
    cnt = np.where(cnt > 0, cnt, np.nan)
    ra = np.sqrt(_twoway_sum((pred_a - target) ** 2, inv1, inv2, w1, w2) / cnt)
    rb = np.sqrt(_twoway_sum((pred_b - target) ** 2, inv1, inv2, w1, w2) / cnt)
    d = ra - rb
    d = d[np.isfinite(d)]
    point_a, point_b = rmse(pred_a, target), rmse(pred_b, target)
    return PairedBootstrapResult(
        rmse_a=point_a, rmse_b=point_b, diff=point_a - point_b,
        ci_low=float(np.quantile(d, 0.025)), ci_high=float(np.quantile(d, 0.975)),
        p_value=float((1 + np.sum(d >= 0)) / (1 + len(d))), n_boot=int(len(d)),
        n_clusters=int(inv1.max() + 1),
    )


def rmse_twoway_ci(pred, target, clusters, clusters2, n_boot=1000, seed=0):
    pred = np.asarray(pred, float)
    target = np.asarray(target, float)
    inv1, inv2, w1, w2 = _twoway_weights(clusters, clusters2, n_boot, seed)
    cnt = _twoway_sum(np.ones_like(target), inv1, inv2, w1, w2)
    r = np.sqrt(_twoway_sum((pred - target) ** 2, inv1, inv2, w1, w2) / np.where(cnt > 0, cnt, np.nan))
    r = r[np.isfinite(r)]
    return float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))


# ---------------------------------------------------------------------------
# Post hoc: symmetric two-sided tests and multiplicity adjustment
# ---------------------------------------------------------------------------


def twoway_rmse_diff_draws(pred_a, pred_b, target, clusters, clusters2, n_boot=1000, seed=0):
    """Replicates of RMSE(A) - RMSE(B) under the two-way (clusters x clusters2)
    pigeonhole bootstrap. Same draws as paired_twoway_bootstrap_rmse.

    Returns (rmse_a, rmse_b, draws). Replicates with no cells are dropped.
    """
    pred_a = np.asarray(pred_a, float)
    pred_b = np.asarray(pred_b, float)
    target = np.asarray(target, float)
    inv1, inv2, w1, w2 = _twoway_weights(clusters, clusters2, n_boot, seed)
    cnt = _twoway_sum(np.ones_like(target), inv1, inv2, w1, w2)
    cnt = np.where(cnt > 0, cnt, np.nan)
    ra = np.sqrt(_twoway_sum((pred_a - target) ** 2, inv1, inv2, w1, w2) / cnt)
    rb = np.sqrt(_twoway_sum((pred_b - target) ** 2, inv1, inv2, w1, w2) / cnt)
    d = ra - rb
    return rmse(pred_a, target), rmse(pred_b, target), d[np.isfinite(d)]


def bootstrap_p_values(draws) -> Dict[str, float]:
    """One- and two-sided bootstrap p-values for H0: diff = 0.

    p_one_sided_a_better = (1 + #{d* >= 0}) / (1 + B) (the pre-registered
    Gate 3A rule). p_one_sided_b_better = (1 + #{d* <= 0}) / (1 + B).
    p_two_sided = min(1, 2 * min of the two), the same rule in both directions.
    """
    d = np.asarray(draws, float)
    b = len(d)
    pa = (1 + np.sum(d >= 0)) / (1 + b)
    pb = (1 + np.sum(d <= 0)) / (1 + b)
    return {"p_one_sided_a_better": float(pa), "p_one_sided_b_better": float(pb),
            "p_two_sided": float(min(1.0, 2.0 * min(pa, pb)))}


def symmetric_paired_test(pred_a, pred_b, target, clusters, clusters2, n_boot=1000, seed=0,
                          level: float = 0.95) -> Dict[str, float]:
    """Two-sided paired two-way bootstrap test of RMSE(A) vs RMSE(B).

    One rule for both directions: the percentile interval at `level` decides.
    verdict = "a_better" if the CI lies below 0, "b_better" if above 0, else
    "no_significant_difference".
    """
    ra, rb, d = twoway_rmse_diff_draws(pred_a, pred_b, target, clusters, clusters2, n_boot, seed)
    lo, hi = np.quantile(d, [(1 - level) / 2, 1 - (1 - level) / 2])
    verdict = "a_better" if hi < 0 else ("b_better" if lo > 0 else "no_significant_difference")
    out = {"rmse_a": ra, "rmse_b": rb, "diff_a_minus_b": ra - rb, "ci_low": float(lo), "ci_high": float(hi),
           "verdict": verdict, "n_boot": int(len(d))}
    out.update(bootstrap_p_values(d))
    return out


def holm_adjust(p) -> np.ndarray:
    """Holm (1979) step-down adjusted p-values (family-wise error control)."""
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p, kind="mergesort")
    adj = np.empty(m)
    running = 0.0
    for rank, j in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[j]))
        adj[j] = running
    return adj


def bonferroni_adjust(p) -> np.ndarray:
    p = np.asarray(p, float)
    return np.minimum(1.0, len(p) * p)


def summarize_predictions(
    preds: Dict[str, Dict[str, np.ndarray]],
    targets: Dict[str, np.ndarray],
    clusters: Sequence,
    reference: str,
    metrics: Sequence[str] = ("pass_pow_k", "pass_at_k", "wedge", "pass_at_1"),
    n_boot: int = 1000,
    seed: int = 0,
    mask: Optional[np.ndarray] = None,
    clusters2: Optional[Sequence] = None,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """RMSE table plus paired bootstrap of `reference` against every other model.

    preds[model][metric] and targets[metric] are aligned cell arrays. With
    clusters2 (e.g. the held-out pair), the bootstrap is two-way.
    """
    clusters = np.asarray(clusters)
    c2 = None if clusters2 is None else np.asarray(clusters2)
    if mask is None:
        mask = np.ones(len(clusters), dtype=bool)
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for metric in metrics:
        tgt = np.asarray(targets[metric])[mask]
        cl = clusters[mask]
        cl2 = None if c2 is None else c2[mask]
        out[metric] = {}
        for name, pm in preds.items():
            pa = np.asarray(pm[metric])[mask]
            if cl2 is None:
                lo, hi = rmse_cluster_ci(pa, tgt, cl, n_boot=n_boot, seed=seed)
            else:
                lo, hi = rmse_twoway_ci(pa, tgt, cl, cl2, n_boot=n_boot, seed=seed)
            entry = {"rmse": rmse(pa, tgt), "ci95_low": lo, "ci95_high": hi}
            if name != reference:
                ref_pred = np.asarray(preds[reference][metric])[mask]
                if cl2 is None:
                    res = paired_cluster_bootstrap_rmse(ref_pred, pa, tgt, cl, n_boot=n_boot, seed=seed)
                    entry["paired_vs_reference"] = res.as_dict()
                else:
                    res = paired_twoway_bootstrap_rmse(ref_pred, pa, tgt, cl, cl2, n_boot=n_boot, seed=seed)
                    entry["paired_vs_reference"] = res.as_dict()
                    entry["paired_vs_reference"]["clustering"] = "two-way task x pair"
                    res1 = paired_cluster_bootstrap_rmse(ref_pred, pa, tgt, cl, n_boot=n_boot, seed=seed)
                    entry["paired_vs_reference_task_only"] = res1.as_dict()
            out[metric][name] = entry
        out[metric]["_n_cells"] = {"n": int(mask.sum())}
    return out
