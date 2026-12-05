"""Dollar-optimal evaluation design and RLVR wedge task selection.

Part 1: paired checkpoint A/B power.
    Two checkpoints A and B run on the same fixed task set. For task i the
    fitted Hurdle-BB-IRT gives survival s_i, semantic mean mu_i and semantic
    intraclass correlation rho_i. Conditional on the fixed task set, each cell
    has a latent solve probability P ~ Beta(mu, rho), and trials are iid given
    P. The per-trial noise of a fixed checkpoint is therefore
        E[P (1 - P)] = mu (1 - mu) (1 - rho)          (semantic, with retry)
        E[r (1 - r)], r = s P                         (raw, no retry)
    where E[r (1 - r)] = s mu - s^2 (mu^2 + rho mu (1 - mu)).
    High rho (consistent agents) means low per-trial noise, so repeated
    trials buy little and tasks buy more.

    Alternative: B = A with the same logit shift Delta on every cell's latent
    P (P_B = expit(logit P_A + Delta)), chosen so the raw Pass@1 averaged over
    ALL benchmark tasks rises by `delta` (5 points). Expectations over the
    Beta law of P use 64 midpoint quantiles.
    Test statistic: mean over the selected tasks of the paired difference.
    Power = Phi(E / SD - z_{1 - alpha/2}).

    Design space: task subset (size I, chosen by a rule), trials per task K,
    and Stage-1 retry flag. With retry, an aborted trial is re-run until it
    survives (expected cost per clean trial c_ok + c_abort (1 - s) / s), and
    the test uses semantic outcomes. Without retry, aborts score 0.

Part 2: leaderboard rank fidelity (Kendall tau) under subsampled designs,
    evaluated empirically on held-out (newest) pairs.

Part 3: RLVR prompt selection. For a GRPO-style group of G rollouts, the
    advantage is non-zero only if the group has mixed outcomes. The probability
    of a mixed group is exactly Pass@G - Pass^G, the dispersion wedge. We rank
    tasks by the predicted Stage-2 wedge and compare with the 30%-70% pass-rate
    filter of Ndzomga (arXiv:2603.23749).
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import kendalltau, norm


# ---------------------------------------------------------------------------
# Part 1: analytic paired A/B power
# ---------------------------------------------------------------------------


@dataclass
class TaskParams:
    """Per-task parameters of checkpoint A (arrays of equal length)."""

    s: np.ndarray       # Stage-1 survival probability
    mu: np.ndarray      # Stage-2 semantic mean
    rho: np.ndarray     # Stage-2 semantic ICC
    c_ok: np.ndarray    # USD per surviving trial
    c_abort: np.ndarray  # USD per aborted trial

    def __post_init__(self):
        for f in ("s", "mu", "rho", "c_ok", "c_abort"):
            setattr(self, f, np.asarray(getattr(self, f), dtype=float))

    @property
    def n(self) -> int:
        return len(self.mu)


_NQ = 64


def _beta_nodes(mu, rho, nq: int = _NQ) -> np.ndarray:
    """(n, nq) midpoint quantiles of Beta(mu phi, (1 - mu) phi), phi = (1 - rho) / rho."""
    from scipy.stats import beta as beta_dist

    mu = np.clip(np.asarray(mu, float), 1e-6, 1 - 1e-6)
    rho = np.clip(np.asarray(rho, float), 1e-6, 1 - 1e-6)
    phi = (1 - rho) / rho
    u = (np.arange(nq) + 0.5) / nq
    q = beta_dist.ppf(u[None, :], (mu * phi)[:, None], ((1 - mu) * phi)[:, None])
    return np.clip(q, 1e-12, 1 - 1e-12)


def _shifted(p, shift):
    return expit(logit(p) + shift)


_NXI = 12


def _xi_nodes(sigma_xi: float):
    """Gauss-Hermite nodes and weights for xi ~ N(0, sigma_xi^2)."""
    if sigma_xi <= 0:
        return np.zeros(1), np.ones(1)
    x, w = np.polynomial.hermite.hermgauss(_NXI)
    return x * np.sqrt(2.0) * sigma_xi, w / np.sqrt(np.pi)


def _gain_grid(s, mu, rho, shift, retry, sigma_xi):
    """Arrays over (task, Beta node, xi node) of A and B success probabilities."""
    q = _beta_nodes(mu, rho)[:, :, None]  # (n, nq, 1)
    xi, w = _xi_nodes(sigma_xi)
    qb = _shifted(q, shift + xi[None, None, :])  # (n, nq, nxi)
    if retry:
        ra, rb = q, qb
    else:
        s3 = np.asarray(s, float)[:, None, None]
        ra, rb = s3 * q, s3 * qb
    return ra, rb, w


def _task_moments(s, mu, rho, shift, retry: bool, sigma_xi: float = 0.0):
    """Per-task gain mean and variance and per-trial noise.

    B differs from A by the logit shift Delta + xi_i in every cell of task i,
    with a task-by-checkpoint interaction xi_i ~ N(0, sigma_xi^2). Returns
    eff_i = E[g_i], var_g_i = Var(g_i) over the Beta law of P_A and xi_i,
    noise_alt_i = E[r_A(1-r_A)] + E[r_B(1-r_B)] (per trial, both arms), and
    noise_null_i = 2 E[r_A(1-r_A)].
    """
    ra, rb, w = _gain_grid(s, mu, rho, shift, retry, sigma_xi)
    g = rb - ra
    wq = 1.0 / ra.shape[1]
    eff = (g * w[None, None, :]).sum(axis=2).mean(axis=1)
    e2 = ((g**2) * w[None, None, :]).sum(axis=2).mean(axis=1)
    var_g = np.maximum(e2 - eff**2, 0.0)
    na = (ra * (1 - ra)).mean(axis=(1, 2))
    nb = ((rb * (1 - rb)) * w[None, None, :]).sum(axis=2).mean(axis=1)
    del wq
    return eff, var_g, na + nb, 2.0 * na


def shift_for_delta(tp: TaskParams, delta: float, sigma_xi: float = 0.0) -> float:
    """Delta such that the benchmark-wide mean raw gain equals `delta`."""

    def gap(d):
        return np.mean(_task_moments(tp.s, tp.mu, tp.rho, d, False, sigma_xi)[0]) - delta

    hi = 1.0
    while gap(hi) < 0:
        hi *= 2.0
        if hi > 64:
            raise ValueError("delta is not reachable by a logit shift")
    return brentq(gap, -hi, hi)


def cell_cost(tp: TaskParams, k: int, retry: bool) -> np.ndarray:
    """Expected USD per cell for K trials (one checkpoint)."""
    s = np.clip(tp.s, 1e-6, 1.0)
    if retry:
        return k * (tp.c_ok + tp.c_abort * (1 - s) / s)
    return k * (s * tp.c_ok + (1 - s) * tp.c_abort)


def _moments_cached(tp, shift, retry, sigma_xi, cache):
    key = (retry, sigma_xi)
    if cache is None or key not in cache:
        val = _task_moments(tp.s, tp.mu, tp.rho, shift, retry, sigma_xi)
        if cache is None:
            return val
        cache[key] = val
    return cache[key]


def design_power(
    tp: TaskParams, idx: np.ndarray, k: int, retry: bool, shift: float, alpha: float = 0.05,
    _cache: Optional[Dict] = None, sigma_xi: float = 0.0,
) -> Dict[str, float]:
    """Targeted design: conditional z-test of 'no change on the tasks idx'.

    Under the sharp null the paired mean has variance sum noise_null / (K n^2).
    Under the alternative it has mean mean(eff) and variance
    (sum var_g + sum noise_alt / K) / n^2. The estimand is the gain on the
    selected tasks, not on the whole benchmark.
    """
    eff_all, var_g_all, n_alt_all, n_null_all = _moments_cached(tp, shift, retry, sigma_xi, _cache)
    n = len(idx)
    effect = eff_all[idx].mean()
    se0 = np.sqrt(n_null_all[idx].sum() / k) / n
    sd1 = np.sqrt(var_g_all[idx].sum() + n_alt_all[idx].sum() / k) / n
    z = norm.ppf(1 - alpha / 2)
    power = norm.cdf((effect - z * se0) / sd1) + norm.cdf((-effect - z * se0) / sd1)
    sub = TaskParams(tp.s[idx], tp.mu[idx], tp.rho[idx], tp.c_ok[idx], tp.c_abort[idx])
    cost = 2.0 * cell_cost(sub, k, retry).sum()
    return dict(power=float(power), cost_usd=float(cost), effect=float(effect), sd=float(sd1), se_null=float(se0))


def design_power_random(
    tp: TaskParams, n_tasks: int, k: int, retry: bool, shift: float, alpha: float = 0.05,
    _cache: Optional[Dict] = None, sigma_xi: float = 0.0, population: str = "finite",
) -> Dict[str, float]:
    """Estimand-preserving design: random task subset, paired t-test over tasks.

    The estimand is the benchmark-wide mean gain. The t-test standard error
    estimates the per-task spread of differences, S_eff^2 + mean var_g +
    mean noise_alt / K, divided by I.

    population="finite" (default, pre-registered): the I tasks are drawn
    without replacement from the fixed N-task benchmark, so the true variance
    of the subset mean applies the factor (1 - I/N) to the S_eff^2 term.
    population="finite_fixed_cells" (post hoc): the same, and the two
    checkpoints' latent cell rates and task-by-checkpoint shifts are also
    fixed, so (1 - I/N) applies to S_eff^2 + mean var_g. At I = N only
    the trial noise is left. This is the variance of a bootstrap that draws
    tasks without replacement and resamples trials.
    population="infinite" (post hoc): tasks are iid draws from a task
    superpopulation (equivalently, drawn with replacement), so no factor.
    """
    if population not in ("finite", "finite_fixed_cells", "infinite"):
        raise ValueError(population)
    eff, var_g, n_alt, _ = _moments_cached(tp, shift, retry, sigma_xi, _cache)
    big_n = tp.n
    s2_eff = eff.var(ddof=1) if big_n > 1 else 0.0
    within = var_g.mean() + n_alt.mean() / k
    se_t = np.sqrt((s2_eff + within) / n_tasks)
    fpc = 1.0 if population == "infinite" else (1 - n_tasks / big_n)
    if population == "finite_fixed_cells":
        sd_true = np.sqrt((fpc * (s2_eff + var_g.mean()) + n_alt.mean() / k) / n_tasks)
    else:
        sd_true = np.sqrt((fpc * s2_eff + within) / n_tasks)
    effect = eff.mean()
    z = norm.ppf(1 - alpha / 2)
    power = norm.cdf((effect - z * se_t) / sd_true) + norm.cdf((-effect - z * se_t) / sd_true)
    cost = 2.0 * n_tasks * cell_cost(tp, k, retry).mean()
    return dict(power=float(power), cost_usd=float(cost), effect=float(effect), sd=float(sd_true), se_null=float(se_t))


def task_order(tp: TaskParams, rule: str, shift: float, retry: bool, k_ref: int = 1, seed: int = 0,
               sigma_xi: float = 0.0) -> np.ndarray:
    """Task ranking for the targeted design: decreasing signal^2 / (noise * cost)."""
    if rule == "all_random":
        return np.random.default_rng(seed).permutation(tp.n)
    if rule == "info_per_dollar":
        eff, var_g, n_alt, _ = _task_moments(tp.s, tp.mu, tp.rho, shift, retry, sigma_xi)
        cost = cell_cost(tp, k_ref, retry)
        score = eff**2 / (np.maximum(var_g + n_alt, 1e-12) * np.maximum(cost, 1e-12))
        return np.argsort(-score, kind="mergesort")
    raise ValueError(rule)


def optimize_design(
    tp: TaskParams,
    delta: float = 0.05,
    target_power: float = 0.80,
    alpha: float = 0.05,
    k_grid: Sequence[int] = tuple(range(1, 11)),
    min_tasks: int = 5,
    baseline_k: int = 5,
    retry_options: Sequence[bool] = (False,),
    sigma_xi: float = 0.0,
    design: str = "random",
) -> Dict:
    """Cheapest (I, K, retry) reaching `target_power`, against the full design.

    design="random": random task subsets and a paired t-test (estimand =
        benchmark mean gain). The reference uses the same test on all tasks.
    design="targeted": info-per-dollar task subset and the conditional z-test
        (estimand = gain on the selected tasks). The reference is the
        conditional z-test on all tasks.
    Reference: all tasks, K = baseline_k, no retry ("89 x 5"). If it is
    under-powered, the reference becomes the cheapest all-task no-retry design
    with K >= baseline_k (K <= 40) that reaches the target, else None.
    """
    shift = shift_for_delta(tp, delta, sigma_xi)
    all_idx = np.arange(tp.n)
    cache: Dict = {}

    def power_of(n_t, k, retry, order=None):
        if design == "random":
            return design_power_random(tp, n_t, k, retry, shift, alpha, cache, sigma_xi)
        idx = all_idx if order is None else order[:n_t]
        return design_power(tp, idx, k, retry, shift, alpha, cache, sigma_xi)

    ref = power_of(tp.n, baseline_k, False)
    reference = dict(rule="all_tasks", n_tasks=tp.n, k=baseline_k, retry=False, **ref)
    ref_family = [dict(k=k, **power_of(tp.n, k, False)) for k in range(1, 41)]
    if ref["power"] < target_power:
        ok = [r for r in ref_family if r["k"] >= baseline_k and r["power"] >= target_power]
        reference = dict(rule="all_tasks", n_tasks=tp.n, retry=False, **ok[0]) if ok else None
    best, frontier = None, []
    for retry in retry_options:
        order = task_order(tp, "info_per_dollar", shift, retry, sigma_xi=sigma_xi) if design == "targeted" else None
        for k in k_grid:
            for n_t in range(min_tasks, tp.n + 1):
                r = power_of(n_t, k, retry, order)
                if r["power"] >= target_power:
                    d = dict(rule="random" if design == "random" else "info_per_dollar", n_tasks=n_t, k=k, retry=retry, **r)
                    frontier.append(d)
                    if best is None or d["cost_usd"] < best["cost_usd"]:
                        best = d
                    break
    saving = None if (best is None or reference is None) else 1.0 - best["cost_usd"] / reference["cost_usd"]
    saving_vs_89x5 = None if best is None else 1.0 - best["cost_usd"] / ref["cost_usd"]
    return dict(
        design=design, sigma_xi=sigma_xi, delta=delta, target_power=target_power, logit_shift=shift,
        reference_89x5=dict(rule="all_tasks", n_tasks=tp.n, k=baseline_k, retry=False, **ref),
        reference=reference, best=best, saving_frac=saving, saving_vs_89x5_cost=saving_vs_89x5,
        frontier=frontier, full_design_power_by_k=ref_family,
    )


def simulate_power(
    tp: TaskParams, idx: np.ndarray, k: int, retry: bool, shift: float,
    n_sim: int = 4000, alpha: float = 0.05, seed: int = 0, sigma_xi: float = 0.0,
    design: str = "targeted",
) -> float:
    """Monte Carlo check of the analytic power formulas under the same model.

    This checks the algebra (normal approximation, variance terms), not the
    model assumptions. design="random" draws a fresh random subset of
    len(idx) tasks per replicate and applies a paired t-test.
    """
    rng = np.random.default_rng(seed)
    big_n = tp.n
    rej = 0
    z = norm.ppf(1 - alpha / 2)
    for _ in range(n_sim):
        sel = rng.choice(big_n, size=len(idx), replace=False) if design == "random" else np.asarray(idx)
        s, mu, rho = tp.s[sel], np.clip(tp.mu[sel], 1e-6, 1 - 1e-6), np.clip(tp.rho[sel], 1e-6, 1 - 1e-6)
        phi = (1 - rho) / rho
        pa = np.clip(rng.beta(mu * phi, (1 - mu) * phi), 1e-12, 1 - 1e-12)
        xi = rng.normal(0.0, sigma_xi, size=len(sel)) if sigma_xi > 0 else 0.0
        pb = _shifted(pa, shift + xi)
        ra, rb = (pa, pb) if retry else (s * pa, s * pb)
        d = rng.binomial(k, rb) / k - rng.binomial(k, ra) / k
        n = len(sel)
        if design == "random":
            stat = d.mean() / (d.std(ddof=1) / np.sqrt(n))
        else:
            # Sharp-null conditional SE with the oracle per-cell A rate.
            v0 = 2 * (ra * (1 - ra)) / k
            stat = d.mean() / (np.sqrt(v0.sum()) / n)
        rej += abs(stat) > z
    return rej / n_sim


def empirical_ab_power(
    ya: np.ndarray, yb: np.ndarray, cost_a: np.ndarray, cost_b: np.ndarray,
    designs: Sequence[tuple], n_rep: int = 300, alpha: float = 0.05, seed: int = 0,
    task_sampling: str = "with_replacement",
) -> List[Dict]:
    """Bootstrap power of real A/B comparisons (no model assumptions).

    ya, yb: (n_tasks, 5) raw outcomes of two real agents on the same tasks.
    A replicate of design (I, K) draws I tasks and, per drawn task, K trials
    with replacement for each agent, then runs a two-sided paired t-test over
    tasks. Power counts rejections whose sign matches the full-data
    difference. Cost = K x (per-trial USD of A + B) summed over the drawn
    tasks, averaged over replicates.

    task_sampling="with_replacement" (default, pre-registered) treats the
    benchmark as a sample from a task superpopulation; it matches
    design_power_random(population="infinite"). "without_replacement" (post
    hoc) draws a random I-subset of the fixed benchmark (all tasks at I = N);
    it matches design_power_random(population="finite_fixed_cells").
    """
    from scipy.stats import t as t_dist

    if task_sampling not in ("with_replacement", "without_replacement"):
        raise ValueError(task_sampling)
    rng = np.random.default_rng(seed)
    n_t, n_r = ya.shape
    sign = np.sign(yb.mean() - ya.mean())
    out = []
    for (n_sel, k) in designs:
        if task_sampling == "with_replacement":
            tsel = rng.integers(0, n_t, size=(n_rep, n_sel))
        else:
            tsel = np.argsort(rng.random((n_rep, n_t)), axis=1)[:, :n_sel]
        ra = rng.integers(0, n_r, size=(n_rep, n_sel, k))
        rb = rng.integers(0, n_r, size=(n_rep, n_sel, k))
        a = ya[tsel[:, :, None], ra].mean(axis=2)
        b = yb[tsel[:, :, None], rb].mean(axis=2)
        d = b - a
        sd = d.std(axis=1, ddof=1)
        mean = d.mean(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            tstat = mean / (sd / np.sqrt(n_sel))
        crit = t_dist.ppf(1 - alpha / 2, n_sel - 1)
        rej = (np.abs(tstat) > crit) & (np.sign(mean) == sign) & (sd > 0)
        cost = float((k * (cost_a[tsel] + cost_b[tsel])).sum(axis=1).mean())
        out.append(dict(n_tasks=int(n_sel), k=int(k), power=float(rej.mean()), cost_usd=cost))
    return out


# ---------------------------------------------------------------------------
# Part 2: empirical rank fidelity on held-out pairs
# ---------------------------------------------------------------------------


def rank_fidelity_designs(
    trials5: pd.DataFrame,
    cost_cell: pd.DataFrame,
    task_orders: Dict[str, np.ndarray],
    tasks: Sequence[str],
    pairs: Sequence[tuple],
    i_grid: Sequence[int],
    k_grid: Sequence[int] = (1, 2, 3, 4, 5),
    n_rep: int = 50,
    seed: int = 0,
    tau_target: float = 0.90,
) -> Dict:
    """Kendall tau of subsampled leaderboards vs the full 5-trial leaderboard.

    trials5: rows (model_id, harness_id, task_id, rank, Y_raw) with rank 0..4.
    cost_cell: (model_id, harness_id, task_id, cost_usd_mean) per trial.
    task_orders: rule -> array of task names in selection order. A rule named
        "random" draws a fresh random subset in every replicate.
    """
    rng = np.random.default_rng(seed)
    tasks = list(tasks)
    t_idx = {t: j for j, t in enumerate(tasks)}
    p_idx = {p: j for j, p in enumerate(pairs)}
    y = np.full((len(pairs), len(tasks), 5), np.nan)
    sub = trials5[[(m, h) in p_idx for m, h in zip(trials5.model_id, trials5.harness_id)]]
    sub = sub[sub.task_id.isin(t_idx)]
    y[[p_idx[(m, h)] for m, h in zip(sub.model_id, sub.harness_id)], [t_idx[t] for t in sub.task_id], sub["rank"].to_numpy()] = sub["Y_raw"].to_numpy()
    if np.isnan(y).any():
        raise ValueError("rank fidelity needs complete 5-trial cells for the held-out pairs")
    c = np.zeros((len(pairs), len(tasks)))
    cc = cost_cell[[(m, h) in p_idx for m, h in zip(cost_cell.model_id, cost_cell.harness_id)]]
    cc = cc[cc.task_id.isin(t_idx)]
    c[[p_idx[(m, h)] for m, h in zip(cc.model_id, cc.harness_id)], [t_idx[t] for t in cc.task_id]] = cc["cost_usd_mean"].to_numpy()
    full_score = y.mean(axis=(1, 2))
    full_cost = 5.0 * c.sum()
    rows = []
    for rule, order in task_orders.items():
        for n_t in i_grid:
            for k in k_grid:
                taus, costs = [], []
                for r in range(n_rep):
                    if rule == "random":
                        sel = rng.choice(len(tasks), size=n_t, replace=False)
                    else:
                        sel = np.array([t_idx[t] for t in order[:n_t]])
                    trial_sel = np.stack([rng.choice(5, size=k, replace=False) for _ in range(len(sel))])
                    sc = np.array([
                        np.mean([y[p, sel[j], trial_sel[j]].mean() for j in range(len(sel))]) for p in range(len(pairs))
                    ])
                    tau, _ = kendalltau(sc, full_score)
                    taus.append(0.0 if np.isnan(tau) else tau)
                    costs.append(k * c[:, sel].sum())
                rows.append(dict(rule=rule, n_tasks=int(n_t), k=int(k), mean_tau=float(np.mean(taus)),
                                 p10_tau=float(np.quantile(taus, 0.1)), cost_usd=float(np.mean(costs)),
                                 cost_frac=float(np.mean(costs) / full_cost)))
    df = pd.DataFrame(rows)
    best = {}
    for rule in task_orders:
        ok = df[(df.rule == rule) & (df.mean_tau >= tau_target)]
        best[rule] = None if ok.empty else ok.sort_values("cost_usd").iloc[0].to_dict()
    return dict(tau_target=tau_target, full_cost_usd=float(full_cost), n_pairs=len(pairs),
                n_tasks_total=len(tasks), grid=rows, best=best)


# ---------------------------------------------------------------------------
# Part 3: RLVR wedge selection
# ---------------------------------------------------------------------------


def ndzomga_filter(pass_rate: np.ndarray, lo: float = 0.30, hi: float = 0.70) -> np.ndarray:
    """Boolean mask of tasks whose (historical) pass rate lies in [lo, hi]."""
    pr = np.asarray(pass_rate, dtype=float)
    return (pr >= lo) & (pr <= hi)


def top_n_mask(score: np.ndarray, n: int) -> np.ndarray:
    order = np.argsort(-np.asarray(score, dtype=float), kind="mergesort")
    m = np.zeros(len(score), dtype=bool)
    m[order[:n]] = True
    return m


def mixed_group_rate(successes: np.ndarray, trials: np.ndarray) -> np.ndarray:
    """1 if a group of `trials` rollouts has both a success and a failure."""
    s = np.asarray(successes)
    t = np.asarray(trials)
    return ((s > 0) & (s < t)).astype(float)
