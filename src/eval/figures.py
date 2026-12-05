"""Figures 2-4 for the CS321M paper, built only from outputs/phase3/*.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "legend.fontsize": 6.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

SHORT = {
    "HurdleBBIRT": "Hurdle-BB-IRT (ours)",
    "EmpiricalPassAt1PlugIn": "Pass@1 plug-in",
    "TwoPLIRT": "2PL IRT",
    "BinarizedBackboneScaffoldIRT": "Backbone+Scaffold IRT",
    "ClampedBetaIRT": "Clamped Beta-IRT (adapted)",
    "HierarchicalBinomialGLMM": "Binomial GLMM",
    "SingleHarnessBetaBinomial": "Single-system BB (adapted)",
}
COLORS = ["#c0392b", "#7f8c8d", "#95a5a6", "#2980b9", "#8e44ad", "#27ae60", "#d35400", "#16a085"]
METRIC_LABEL = {"pass_pow_k": r"Pass$^5$", "pass_at_k": "Pass@5", "wedge": "Wedge", "pass_at_1": "Pass@1"}


def _load(out: Path, name: str):
    p = out / name
    return json.loads(p.read_text()) if p.exists() else None


def fig2(out: Path):
    """Paired RMSE gap (baseline - ours) with 95% task-cluster bootstrap CIs.

    Positive = Hurdle-BB-IRT has the lower RMSE. The Pass@1 plug-in is far
    off-scale and is left to Table 1.
    """
    tables = _load(out, "holdout_rmse_tables.json")
    if tables is None:
        return
    panels = [k for k in ("lopo_k0=0", "lopo_k0=2", "temporal_anchor_k0=0", "temporal_anchor_k0=2") if k in tables]
    titles = {"lopo_k0=0": r"(a) LOPO, $K_0=0$", "lopo_k0=2": r"(b) LOPO, $K_0=2$",
              "temporal_anchor_k0=0": "(c) Temporal (18-task)\n$K_0=0$",
              "temporal_anchor_k0=2": "(d) Temporal (18-task)\n$K_0=2$"}
    metrics = ["pass_pow_k", "pass_at_k", "wedge", "pass_at_1"]
    base = ["HierarchicalBinomialGLMM", "BinarizedBackboneScaffoldIRT", "ClampedBetaIRT", "TwoPLIRT",
            "SingleHarnessBetaBinomial"]
    cols = {"HierarchicalBinomialGLMM": "#27ae60", "BinarizedBackboneScaffoldIRT": "#2980b9",
            "ClampedBetaIRT": "#8e44ad", "TwoPLIRT": "#d35400", "SingleHarnessBetaBinomial": "#7f8c8d"}
    marks = {"HierarchicalBinomialGLMM": "o", "BinarizedBackboneScaffoldIRT": "s", "ClampedBetaIRT": "D",
             "TwoPLIRT": "^", "SingleHarnessBetaBinomial": "v"}
    fig, axes = plt.subplots(1, len(panels), figsize=(7.0, 2.1), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, key in zip(axes, panels):
        t = tables[key]["full"]
        w = 0.75 / len(base)
        for j, m in enumerate(base):
            xs, ys, lo, hi = [], [], [], []
            for i, x in enumerate(metrics):
                e = t[x].get(m)
                if e is None:
                    continue
                pr = e["paired_vs_reference"]
                d = -pr["diff_a_minus_b"]  # baseline - ours
                xs.append(i + (j - (len(base) - 1) / 2) * w)
                ys.append(d)
                lo.append(d - (-pr["ci95_high"]))
                hi.append((-pr["ci95_low"]) - d)
            ax.errorbar(xs, ys, yerr=[lo, hi], fmt=marks[m], ms=2.6, lw=0.7, capsize=0, color=cols[m],
                        label=SHORT.get(m, m))
        ax.axhline(0, color="black", lw=0.5)
        ax.set_xticks(np.arange(len(metrics)))
        ax.set_xticklabels([r"P$^5$", "P@5", "$W_5$", "P@1"])
        ax.set_title(titles[key])
        n = t["_meta"]
        ax.text(0.03, 0.97, f"{n['n_pairs']} pairs", transform=ax.transAxes, ha="left", va="top", fontsize=6)
    axes[0].set_ylabel("RMSE(baseline) - RMSE(ours)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(out / "fig2_holdout_rmse.pdf", bbox_inches="tight")
    fig.savefig(out / "fig2_holdout_rmse.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig3(out: Path):
    f = _load(out, "full_fit_params.json")
    if f is None:
        return
    pm = f["per_model"]
    th = np.array([r["theta"] for r in pm])
    ka = np.array([r["kappa"] for r in pm])
    ths = np.array([r["theta_sd"] for r in pm])
    kas = np.array([r["kappa_sd"] for r in pm])
    al = np.array([r["alpha"] for r in pm])
    fig, ax = plt.subplots(figsize=(3.3, 2.5))
    ax.errorbar(th, ka, xerr=1.96 * ths, yerr=1.96 * kas, fmt="none", ecolor="#bbbbbb", lw=0.5, zorder=1)
    sc = ax.scatter(th, ka, c=al, cmap="coolwarm_r", s=18, edgecolor="black", linewidth=0.3, zorder=2)
    cb = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.02)
    cb.set_label(r"Stage-1 completion $\hat\alpha_m$", fontsize=6.5, labelpad=6)
    cb.ax.tick_params(labelsize=6)
    order = np.argsort(th)
    lab = {
        int(order[-1]): (3.1, 0.72, "right"),
        int(order[0]): (-5.1, 0.56, "left"),
        int(np.argmax(ka)): (-0.6, 0.86, "right"),
        int(np.argmin(ka)): (-5.1, -0.72, "left"),
    }
    for j, (tx, ty, ha) in lab.items():
        ax.annotate(
            pm[j]["model_id"], (th[j], ka[j]), fontsize=5.3, xytext=(tx, ty), textcoords="data", ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color="#777777", lw=0.45, shrinkA=1, shrinkB=2),
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88),
        )
    ax.set_xlim(min(th - 1.96 * ths) - 0.35, max(th + 1.96 * ths) + 0.35)
    ax.set_ylim(min(ka - 1.96 * kas) - 0.18, max(ka + 1.96 * kas) + 0.22)
    ax.axhline(0, color="black", lw=0.3, ls=":")
    ax.axvline(0, color="black", lw=0.3, ls=":")
    ax.set_xlabel(r"Stage-2 capability $\hat\theta_m$ (logit)")
    ax.set_ylabel(r"Residual dispersion $\hat\kappa_m$ (logit $\rho$)")
    ax.set_title(f"Kendall $\\tau(\\hat\\theta,\\hat\\kappa)$ = {f['theta_kappa_kendall_tau']:.2f} (p = {f['theta_kappa_kendall_p']:.2g})")
    fig.tight_layout()
    fig.savefig(out / "fig3_capability_vs_consistency.pdf", bbox_inches="tight")
    fig.savefig(out / "fig3_capability_vs_consistency.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig4(out: Path):
    cost = _load(out, "cost_allocator_ab.json")
    rl = _load(out, "rlvr_wedge_selection.json")
    rank = _load(out, "rank_fidelity_tau.json")
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3))
    ax = axes[0]
    if cost and cost.get("mc_power_check"):
        mcr = cost["mc_power_check"].get("random")
        mct = cost["mc_power_check"].get("targeted")
        if mcr:
            cr = mcr["curve_all_tasks_vary_k"]
            ax.plot([r["cost_usd"] for r in cr], [r["power"] for r in cr], "-o", ms=1.8, color="#7f8c8d",
                    label="All tasks, vary K (t-test)")
            r5 = mcr["reference_89x5"]
            ax.scatter([r5["cost_usd"]], [r5["power"]], marker="s", color="black", s=14, zorder=3, label="89 x 5")
        if mct:
            ct = mct["curve_subset_vary_tasks"]
            bt = mct["best"]
            ax.plot([r["cost_usd"] for r in ct], [r["power"] for r in ct], "-", color="#c0392b",
                    label=f"Targeted subset, K={bt['k']} (z-test)")
            ax.scatter([bt["cost_usd"]], [bt["power"]], marker="*", color="#c0392b", s=40, zorder=3)
        ax.axhline(0.8, color="black", lw=0.4, ls="--")
        ax.set_xscale("log")
        ax.set_xlabel("Expected A/B cost (USD, log)")
        ax.set_ylabel("Power (5-pt Pass@1 gain)")
        ax.set_title("(a) A/B power, median anchor")
        ax.legend(frameon=True, facecolor="white", framealpha=0.88, edgecolor="none", fontsize=5.1, loc="lower right")
        ax.set_ylim(0, 1.06)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax = axes[1]
    if rank:
        cols = {"random": "#7f8c8d", "ndzomga_30_70": "#2980b9", "irt_info_per_dollar": "#c0392b"}
        names = {"random": "Random tasks", "ndzomga_30_70": "30-70% filter [2603.23749]", "irt_info_per_dollar": "IRT info per USD"}
        for rule, grid in rank["grids"].items():
            best_by_cost = {}
            for r in grid:
                best_by_cost.setdefault(round(r["cost_frac"], 4), r["mean_tau"])
            pts = sorted((r["cost_frac"], r["mean_tau"]) for r in grid)
            # Pareto frontier: best tau at or below each cost.
            fr, best = [], -1
            for c, t in pts:
                if t > best:
                    fr.append((c, t))
                    best = t
            ax.plot([p[0] for p in fr], [p[1] for p in fr], "-o", ms=2, color=cols.get(rule, "k"), label=names.get(rule, rule))
        ax.axhline(0.9, color="black", lw=0.4, ls="--")
        ax.set_xscale("log")
        ax.set_xlabel("Cost / cost of 89 x 5 (log)")
        ax.set_ylabel(r"Kendall $\tau$ vs full leaderboard")
        ax.set_title(f"(b) Rank fidelity, {rank['n_eval_pairs']} newest pairs")
        ax.set_ylim(0.32, 1.02)
        ax.legend(frameon=True, facecolor="white", framealpha=0.88, edgecolor="none", fontsize=5.2, loc="lower right")
    ax = axes[2]
    prl = _load(out, "posthoc_rlvr.json")
    if prl:
        keys = [k for k in ("lopo_k0=0", "lopo_k0=2") if k in prl]
        sel = ["all_tasks", "hist_30_70", "closest50_p1_HierarchicalBinomialGLMM",
               "closest50_p1_TwoPLIRT", "closest50_p1_HurdleBBIRT", "wedge_raw_hurdle"]
        lab = {
            "all_tasks": "All tasks",
            "hist_30_70": "30-70% hist.",
            "closest50_p1_HierarchicalBinomialGLMM": r"$p_1\to 50\%$ (GLMM)",
            "closest50_p1_TwoPLIRT": r"$p_1\to 50\%$ (2PL)",
            "closest50_p1_HurdleBBIRT": r"$p_1\to 50\%$ (Hurdle)",
            "wedge_raw_hurdle": r"Raw $W_G$ (Hurdle)",
        }
        bcols = ["#bdc3c7", "#2980b9", "#27ae60", "#d35400", "#5dade2", "#c0392b"]
        w = 0.80 / len(sel)
        for j, s in enumerate(sel):
            vals = [prl[k]["mean_mixed_rate_raw"].get(s, np.nan) for k in keys]
            ax.bar(np.arange(len(keys)) + (j - (len(sel) - 1) / 2) * w, vals, width=w,
                   label=lab[s], color=bcols[j])
        ax.set_xticks(np.arange(len(keys)))
        ax.set_xticklabels([r"$K_0=0$ ($G=5$)", r"$K_0=2$ ($G=3$)"][: len(keys)])
        ax.set_ylabel("Realized mixed-group rate")
        ax.set_title("(c) RLVR prompt selection")
        ax.legend(frameon=False, fontsize=4.8, loc="upper center", bbox_to_anchor=(0.5, 1.01),
                  ncol=2, columnspacing=0.6, handlelength=1.0)
        ax.set_ylim(0, 0.80)
    elif rl:
        keys = [k for k in ("lopo_k0=0", "lopo_k0=2") if k in rl]
        sel = ["all_tasks", "ndzomga_hist_30_70", "ndzomga_model_p1_30_70", "wedge_raw_hurdle"]
        lab = {"all_tasks": "All tasks", "ndzomga_hist_30_70": "30-70% hist.", "ndzomga_model_p1_30_70": "30-70% model",
               "wedge_raw_hurdle": "Raw wedge (ours)"}
        w = 0.8 / len(sel)
        for j, s in enumerate(sel):
            vals = [rl[k]["mean_mixed_rate"].get(s, np.nan) for k in keys]
            ax.bar(np.arange(len(keys)) + (j - (len(sel) - 1) / 2) * w, vals, width=w, label=lab[s],
                   color=["#bdc3c7", "#2980b9", "#5dade2", "#c0392b"][j])
        ax.set_xticks(np.arange(len(keys)))
        ax.set_xticklabels([r"$K_0=0$ (G=5)", r"$K_0=2$ (G=3)"][: len(keys)])
        ax.set_ylabel("Realized mixed-group rate")
        ax.set_title("(c) RLVR prompt selection")
        ax.legend(frameon=False, fontsize=5.3, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2)
        ax.set_ylim(0, 0.80)
    fig.tight_layout()
    fig.savefig(out / "fig4_cost_allocator_and_wedge.pdf", bbox_inches="tight")
    fig.savefig(out / "fig4_cost_allocator_and_wedge.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig5(out: Path):
    """Post-hoc reliability diagrams (LOPO K0=0) from posthoc_ablation_reliability.json."""
    rel = _load(out, "posthoc_ablation_reliability.json")
    if rel is None or "lopo_k0=0" not in rel.get("blocks", {}):
        return
    r0 = rel["blocks"]["lopo_k0=0"]
    fig, axes = plt.subplots(1, 2, figsize=(5.8, 2.15))
    specs = [
        (axes[0], "p_all_5_survive", r"Predicted $P(K_{\mathrm{clean}}=5)$",
         r"Observed $P(K_{\mathrm{clean}}=5)$", r"(a) Stage-1 5-trial completion ($K_0=0$)",
         [("a_hurdle", "(a) Binomial S1", "#c0392b", "o"),
          ("b_hurdle_bbstage1", "(b) Beta-Binomial S1", "#2980b9", "s")]),
        (axes[1], "pass_pow_5_raw", r"Predicted raw Pass$^5$",
         r"Observed raw Pass$^5$", r"(b) Raw Pass$^5$ calibration ($K_0=0$)",
         [("a_hurdle", "(a) Binomial S1", "#c0392b", "o"),
          ("b_hurdle_bbstage1", "(b) Beta-Binomial S1", "#2980b9", "s"),
          ("c_bbirt_nohurdle", "(c) 1-stage BB-IRT", "#27ae60", "^")]),
    ]
    for ax, key, xl, yl, title, vlist in specs:
        ax.plot([0, 1], [0, 1], "--", color="#888888", lw=0.6, label="Ideal $y=x$")
        for v, lbl, col, mk in vlist:
            d = r0.get(v, {}).get(key)
            if not d:
                continue
            pts = [b for b in d["bins"] if b["n"] >= 10 and b["mean_pred"] is not None]
            xs = [b["mean_pred"] for b in pts]
            ys = [b["mean_obs"] for b in pts]
            ax.plot(xs, ys, f"-{mk}", ms=3.0, lw=0.9, color=col,
                    label=f"{lbl} (ECE {d['ece']:.3f})")
        ax.set_xlim(0, 1.0)
        ax.set_ylim(0, 1.0)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(title)
        ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none",
                  fontsize=4.9, loc="lower right", bbox_to_anchor=(0.99, 0.01))
    fig.tight_layout()
    fig.savefig(out / "fig5_reliability.pdf", bbox_inches="tight")
    fig.savefig(out / "fig5_reliability.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_all(out: Path):
    out = Path(out)
    fig2(out)
    fig3(out)
    fig4(out)
    fig5(out)
