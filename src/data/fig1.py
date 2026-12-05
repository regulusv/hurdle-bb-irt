"""Figure 1: Stage-1 non-completion breakdown, Pass^5 scatter, and rho attenuation."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "outputs" / "phase1"

_CAT_LABEL = {
    "agent_timeout": "Agent timeout",
    "sandbox_infra": "Sandbox / env start",
    "agent_setup": "Agent setup timeout",
    "api": "Provider API error",
    "verifier": "Verifier error",
    "agent_exit": "Non-zero exit",
    "context_limit": "Context limit",
    "missing_inferred": "Missing slot (inf.)",
    "other": "Other exception",
}


def make_figure(cells: pd.DataFrame, ps: pd.DataFrame, flips: pd.DataFrame, fsum: dict,
                summary: dict) -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8,
        "axes.titlesize": 8.0,
        "axes.labelsize": 7.6,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig = plt.figure(figsize=(7.0, 2.55))
    gs = fig.add_gridspec(1, 5, width_ratios=[1.0, 1.0, 0.05, 0.80, 1.05], wspace=0.28)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    cax = fig.add_subplot(gs[0, 2])
    axC = fig.add_subplot(gs[0, 4])

    q2 = ps[ps["in_2core"].astype(bool)].copy()
    vmax = float(100 * q2["abort_rate"].max()) if len(q2) else 50.0
    norm = matplotlib.colors.Normalize(vmin=0.0, vmax=vmax)

    # ---- Panel (a): Raw vs non-completion-adjusted Pass^5 scatter ----
    axA.plot([0, 0.72], [0, 0.72], "k--", lw=0.6, zorder=1, label="y = x")
    axA.scatter(q2["pass5_raw"], q2["pass5_sem"], c=100 * q2["abort_rate"], cmap="viridis", norm=norm,
                s=16, edgecolor="black", linewidth=0.25, zorder=3)
    axA.set_xlim(0, 0.72)
    axA.set_ylim(0, 0.72)
    axA.set_aspect("equal", adjustable="box")
    axA.set_xlabel(r"Raw $\mathrm{Pass}^5$ (Jeffreys)")
    axA.set_ylabel(r"Stage-2 $\mathrm{Pass}^5_{\mathrm{sem}}$ ($Z=1$)")
    axA.set_title(f"(a) $\\mathrm{{Pass}}^5$ shift ({len(q2)} pairs)")
    axA.legend(loc="upper left", frameon=False)
    for s in ("top", "right"):
        axA.spines[s].set_visible(False)

    # ---- Panel (b): Empirical vs i.i.d. non-completion rho_raw ----
    qb = q2[np.isfinite(q2["rho_raw"]) & np.isfinite(q2["rho_raw_theory"])]
    for _, row in qb.iterrows():
        axB.plot([row.rho_raw_theory, row.rho_sem], [row.rho_raw, row.rho_raw], color="#dddddd", lw=0.45, zorder=1)
    axB.scatter(qb["rho_sem"], qb["rho_raw"], marker="x", s=10, color="#8f8f8f", linewidths=0.6, zorder=2,
                label=r"$\hat\rho_{\mathrm{sem}}$ ($Z=1$)")
    scB = axB.scatter(qb["rho_raw_theory"], qb["rho_raw"], c=100 * qb["abort_rate"], cmap="viridis", norm=norm,
                      s=16, edgecolor="black", linewidth=0.25, zorder=3,
                      label="i.i.d. theory")
    axB.plot([0, 1.0], [0, 1.0], "k--", lw=0.6, zorder=1)
    axB.set_xlim(0, 1.0)
    axB.set_ylim(0, 1.0)
    axB.set_aspect("equal", adjustable="box")
    axB.set_xlabel(r"Predicted $\rho_{\mathrm{raw}}$ (i.i.d. $Z$)")
    axB.set_ylabel(r"Empirical $\hat\rho_{\mathrm{raw}}$")
    axB.set_title(r"(b) $\rho_{\mathrm{raw}}$ vs. i.i.d. theory")
    axB.legend(loc="lower right", frameon=False)
    for s in ("top", "right"):
        axB.spines[s].set_visible(False)

    cb = fig.colorbar(scB, cax=cax)
    cb.set_label(r"$P(Z=0)$ (%)", fontsize=6.8, labelpad=4)
    cb.ax.tick_params(labelsize=6.2)

    # ---- Panel (c): Non-completion breakdown (primary trials) ----
    ab = summary["aborts"]["all_primary"]
    cats = pd.Series(ab["by_category"]).sort_values(ascending=True)
    total = ab["n_trials"]
    shares = 100.0 * cats.values / total
    axC.barh([_CAT_LABEL.get(c, c) for c in cats.index], shares, color="#4a6fa5", height=0.68)
    for i, sh in enumerate(shares):
        axC.text(sh * 1.2 + 1e-3, i, f"{sh:.2f}%", va="center", fontsize=6.2)
    axC.set_xscale("log")
    axC.set_xlim(0.008, 110)
    axC.set_xlabel(r"Primary trials with $Z=0$ (%, log)")
    axC.set_title(f"(c) $Z=0$ types ({100 * ab['p_abort']:.1f}% primary)")
    axC.tick_params(axis="y", labelsize=6.5, length=0)
    for s in ("top", "right"):
        axC.spines[s].set_visible(False)

    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.20, top=0.87)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig1_hurdle_rank_flips.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig1_hurdle_rank_flips.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
