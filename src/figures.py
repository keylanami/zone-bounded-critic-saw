"""
ZB-CRITIC-SAW - manuscript figures (data visualisations).

Every figure is drawn from the experiment tables by code, so it can be
regenerated exactly (Elsevier: data visualisations must be produced by a
reproducible computational method). PNG at 600 dpi and vector PDF with
embedded TrueType fonts are written for each figure.
"""
from __future__ import annotations

import logging
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
import numpy as np                                   # noqa: E402
import pandas as pd                                  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D                  # noqa: E402

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# Palette (validated: categorical slots 1-3 pass all-pairs CVD checks on white)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, BAND = "#e1e0d9", "#c3c2b7", "#eceae4"
METHOD_COLOR = {"CRITIC": BLUE, "Entropy": ORANGE}
METHOD_MARKER = {"CRITIC": "o", "Entropy": "D"}
SEQ = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#1c5cab", "#104281", "#0d366b"]
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQ)
CRIT_LABEL = {"C1": "C1 UMK 2026", "C2": "C2 Population density", "C3": "C3 Poverty rate"}
SCEN_LABEL = {"A": "Scenario A: density = benefit", "B": "Scenario B: density = cost"}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.6,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "pdf.fonttype": 42, "ps.fonttype": 42, "legend.frameon": False,
})


def _save(fig, out_dir: str, name: str) -> list:
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for ext, kw in (("png", {"dpi": 600}), ("pdf", {})):
        p = os.path.join(out_dir, f"{name}.{ext}")
        fig.savefig(p, bbox_inches="tight", pad_inches=0.04, **kw)
        paths.append(p)
    plt.close(fig)
    return paths


def _clean(ax, grid_axis="x"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Figure 2 - weights with bootstrap intervals
# ---------------------------------------------------------------------------
def fig_weights(tables: dict, out_dir: str, name="Fig2_weights_bootstrap") -> list:
    boot = tables["E6_bootstrap_weights"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharex=True)
    crits = ["C1", "C2", "C3"]
    for ax, s in zip(axes, ("A", "B")):
        for ci, c in enumerate(crits):
            for k, m in enumerate(("CRITIC", "Entropy")):
                r = boot[(boot.scenario == s) & (boot.method == m) & (boot.criterion == c)].iloc[0]
                y = ci + (0.17 if k == 0 else -0.17)
                ax.plot([r.w_p2_5, r.w_p97_5], [y, y], color=METHOD_COLOR[m], lw=2, solid_capstyle="round", zorder=2)
                ax.plot(r.w_full_sample, y, METHOD_MARKER[m], ms=6.5, color=METHOD_COLOR[m],
                        mec="white", mew=1.2, zorder=3)
                ax.text(r.w_p97_5 + 0.015, y, f"{r.w_full_sample:.3f}", va="center", ha="left", fontsize=7.2, color=INK2,
                        bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none"), zorder=4)
        ax.axvline(1 / 3, color=MUTED, lw=0.8, zorder=1)
        ax.text(1 / 3, 2.62, "equal weight 1/3", fontsize=7, color=MUTED, ha="center", va="bottom")
        ax.set_yticks(range(3))
        ax.set_yticklabels([CRIT_LABEL[c] for c in crits] if s == "A" else [])
        ax.set_ylim(-0.6, 2.85)
        ax.invert_yaxis()
        ax.set_xlim(0, 0.9)
        ax.set_title(SCEN_LABEL[s], fontsize=8.5)
        _clean(ax, "x")
    fig.supxlabel("Weight (marker = full sample; line = bootstrap 95% interval, 5,000 resamples of the 9 cities)",
                  fontsize=8.5, color=INK2, y=0.06)
    handles = [Line2D([0], [0], marker=METHOD_MARKER[m], color=METHOD_COLOR[m], lw=2, ms=6, mec="white", label=f"{m}-SAW")
               for m in ("CRITIC", "Entropy")]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.55, -0.06))
    fig.tight_layout(w_pad=1.2, rect=(0, 0.06, 1, 1))
    return _save(fig, out_dir, name)


# ---------------------------------------------------------------------------
# Figure 3 - rank acceptability heatmaps (Monte Carlo)
# ---------------------------------------------------------------------------
def fig_rank_acceptability(tables: dict, out_dir: str, scenario="A", eps=10, name=None) -> list:
    acc = tables["E5_mc_rank_acceptability"]
    base = tables["E1_scores_long"]
    order = (base[(base.scenario == scenario) & (base.method == "CRITIC")].sort_values("rank")["city"].tolist())
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1), sharey=True)
    for ax, m in zip(axes, ("CRITIC", "Entropy")):
        sub = acc[(acc.scenario == scenario) & (acc.method == m) & (acc.eps_pct == eps)]
        P = sub.pivot(index="city", columns="rank", values="probability").loc[order].to_numpy()
        ax.imshow(P, cmap=SEQ_CMAP, vmin=0, vmax=1, aspect="auto")
        b = base[(base.scenario == scenario) & (base.method == m)].set_index("city").loc[order, "rank"].to_numpy()
        for i in range(P.shape[0]):
            for k in range(P.shape[1]):
                if P[i, k] >= 0.10:
                    ax.text(k, i, f"{100 * P[i, k]:.0f}", ha="center", va="center", fontsize=7,
                            color="white" if P[i, k] >= 0.5 else INK)
            ax.add_patch(plt.Rectangle((b[i] - 1 - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=0.9))
        ax.set_xticks(range(9))
        ax.set_xticklabels(range(1, 10))
        ax.set_yticks(range(9))
        ax.set_yticklabels(order)
        ax.set_xlabel("Rank")
        ax.set_title(f"{m}-SAW", fontsize=8.5)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.text(0.5, -0.02, f"Cell = % of 10,000 draws (inputs perturbed ±{eps}%); outlined cell = full-sample rank; "
                         f"values <10% not printed. {SCEN_LABEL[scenario]}.", ha="center", fontsize=7.2, color=INK2)
    fig.tight_layout(w_pad=1.0)
    return _save(fig, out_dir, name or f"Fig3_rank_acceptability_{scenario}")


# ---------------------------------------------------------------------------
# Figure 4 - polarity effect (slope chart)
# ---------------------------------------------------------------------------
def fig_polarity(tables: dict, out_dir: str, name="Fig4_polarity_vs_method") -> list:
    pol = tables["E7_polarity_by_city"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2), sharey=True)
    for ax, m in zip(axes, ("CRITIC", "Entropy")):
        for _, r in pol.iterrows():
            a, b = r[f"rank_A_{m}"], r[f"rank_B_{m}"]
            big = abs(b - a) >= 5
            col = BLUE if big else MUTED
            ax.plot([0, 1], [a, b], color=col, lw=2 if big else 1.3, solid_capstyle="round", zorder=3 if big else 2)
            for x, y in ((0, a), (1, b)):
                ax.plot(x, y, "o", ms=6, color=col, mec="white", mew=1.2, zorder=4)
            ax.text(-0.05, a, f"{r.city} ({a})", ha="right", va="center", fontsize=7.4, color=INK if big else INK2)
            ax.text(1.05, b, f"({b}) {r.city}", ha="left", va="center", fontsize=7.4, color=INK if big else INK2)
        ax.set_xlim(-0.75, 1.75)
        ax.set_ylim(9.6, 0.4)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Scenario A\n(density = benefit)", "Scenario B\n(density = cost)"])
        ax.set_yticks([])
        ax.set_title(f"{m}-SAW", fontsize=8.5)
        for sp in ax.spines.values():
            sp.set_visible(False)
    s = tables["E7_polarity_summary"].set_index("comparison")["spearman"]
    note = (f"Rank correlation A vs B: CRITIC {s.iloc[0]:.2f}, Entropy {s.iloc[1]:.2f}.  "
            f"CRITIC vs Entropy within a scenario: A {s.iloc[2]:.2f}, B {s.iloc[3]:.2f}.  Blue = moves 5 or more places.")
    fig.text(0.5, -0.03, note, ha="center", fontsize=7.2, color=INK2)
    fig.tight_layout(w_pad=0.5)
    return _save(fig, out_dir, name)


# ---------------------------------------------------------------------------
# Figure 5 - fares against regulatory bands
# ---------------------------------------------------------------------------
def fig_fares(tables: dict, ds, out_dir: str, scenario="A", methods=("CRITIC",), name=None) -> list:
    fares = tables["E11_fares"]
    band = tables["E5_mc_fare_bands"]
    zone_order = {"II": 0, "III": 1, "I": 2}
    fig, axes = plt.subplots(1, len(methods), figsize=(3.6 * len(methods) + 0.4, 3.3), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], methods):
        sub = fares[(fares.scenario == scenario) & (fares.method == m)]
        f2 = sub[sub.protocol.str.startswith("F2")].set_index("city")
        f2 = f2.assign(order=f2["zone"].map(zone_order)).sort_values(["order", "fare"], ascending=[True, False])
        cities = f2.index.tolist()
        for i, c in enumerate(cities):
            zr = f2.loc[c]
            ax.add_patch(plt.Rectangle((zr.zone_min, i - 0.32), zr.zone_max - zr.zone_min, 0.64,
                                       color=BAND, lw=0, zorder=1))
            for proto, col, mk in (("P1", AQUA, "^"), ("F1", ORANGE, "s")):
                v = sub[(sub.city == c) & sub.protocol.str.startswith(proto)]["fare"].iloc[0]
                ax.plot(v, i, mk, ms=5.5, color=col, mec="white", mew=1.0, zorder=3)
            bb = band[(band.scenario == scenario) & (band.method == m) & (band.eps_pct == 10) & (band.city == c)].iloc[0]
            ax.plot([bb.F2_p2_5, bb.F2_p97_5], [i, i], color=BLUE, lw=2, solid_capstyle="round", zorder=3)
            ax.plot(zr.fare, i, "o", ms=6, color=BLUE, mec="white", mew=1.2, zorder=4)
        ax.set_yticks(range(len(cities)))
        ax.set_yticklabels([f"{c} (Zone {f2.loc[c, 'zone']})" for c in cities])
        ax.set_ylim(len(cities) - 0.5, -0.5)
        ax.set_xlim(2500, 15500)
        ax.set_xticks([4000, 6000, 8000, 10000, 12000, 14000])
        ax.set_xticklabels(["4,000", "6,000", "8,000", "10,000", "12,000", "14,000"])
        ax.set_xlabel("Minimum fare for the first 4 km (IDR)")
        ax.set_title(f"{m}-SAW, {SCEN_LABEL[scenario].split(':')[0]}", fontsize=8.5)
        _clean(ax, "x")
    handles = [plt.Rectangle((0, 0), 1, 1, color=BAND, label="Regulatory band (KP 667/2022)"),
               Line2D([0], [0], marker="o", color=BLUE, lw=2, ms=6, mec="white", label="F2 proposed (line = MC ±10% 95% band)"),
               Line2D([0], [0], marker="s", color=ORANGE, lw=0, ms=5.5, mec="white", label="F1 zone floor × V/mean(V)"),
               Line2D([0], [0], marker="^", color=AQUA, lw=0, ms=5.5, mec="white", label="P1 single reference (paper 1)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.13))
    fig.tight_layout()
    return _save(fig, out_dir, name or f"Fig5_fares_vs_bands_{scenario}_{'_'.join(methods)}")


# ---------------------------------------------------------------------------
# Supplementary - leave-one-out weights
# ---------------------------------------------------------------------------
def fig_loo_weights(tables: dict, out_dir: str, name="FigS1_loo_weights") -> list:
    tr = tables["E3_loo_trials"]
    w0 = tables["E1_weights"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharex=True)
    for ax, s in zip(axes, ("A", "B")):
        for ci, c in enumerate(("C1", "C2", "C3")):
            for k, m in enumerate(("CRITIC", "Entropy")):
                y = ci + (0.17 if k == 0 else -0.17)
                v = tr[(tr.scenario == s) & (tr.method == m)][f"w_{c}"].to_numpy()
                ax.plot([v.min(), v.max()], [y, y], color=METHOD_COLOR[m], lw=1, alpha=0.6, zorder=1)
                ax.plot(v, np.full_like(v, y), "|", ms=8, mew=1.3, color=METHOD_COLOR[m], zorder=2)
                full = w0[(w0.scenario == s) & (w0.method == m)][f"w_{c}"].iloc[0]
                ax.plot(full, y, METHOD_MARKER[m], ms=6, color=METHOD_COLOR[m], mec="white", mew=1.2, zorder=3)
        ax.set_yticks(range(3))
        ax.set_yticklabels([CRIT_LABEL[c] for c in ("C1", "C2", "C3")] if s == "A" else [])
        ax.set_ylim(-0.6, 2.6)
        ax.invert_yaxis()
        ax.set_xlim(0, 0.75)
        ax.set_title(SCEN_LABEL[s], fontsize=8.5)
        _clean(ax, "x")
    fig.supxlabel("Weight (ticks = the 9 leave-one-out samples; marker = full sample)", fontsize=8.5, color=INK2, y=0.06)
    handles = [Line2D([0], [0], marker=METHOD_MARKER[m], color=METHOD_COLOR[m], lw=1, ms=6, mec="white", label=f"{m}-SAW")
               for m in ("CRITIC", "Entropy")]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.55, -0.06))
    fig.tight_layout(w_pad=1.2, rect=(0, 0.06, 1, 1))
    return _save(fig, out_dir, name)


# ---------------------------------------------------------------------------
# Supplementary - weight sensitivity
# ---------------------------------------------------------------------------
def fig_sensitivity(tables: dict, out_dir: str, name="FigS2_weight_sensitivity") -> list:
    g = tables["E4_sensitivity_grid"]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.2), sharex=True, sharey=True)
    cols = {"C1": BLUE, "C2": ORANGE, "C3": AQUA}
    marks = {"C1": "o", "C2": "s", "C3": "^"}
    for r_i, s in enumerate(("A", "B")):
        for c_i, m in enumerate(("CRITIC", "Entropy")):
            ax = axes[r_i, c_i]
            for c in ("C1", "C2", "C3"):
                sub = g[(g.scenario == s) & (g.method == m) & (g.criterion == c)].sort_values("delta_pct")
                x = np.concatenate([sub.delta_pct.to_numpy()[:3], [0], sub.delta_pct.to_numpy()[3:]])
                y = np.concatenate([sub.max_abs_rank_shift.to_numpy()[:3], [0], sub.max_abs_rank_shift.to_numpy()[3:]])
                dodge = {"C1": -0.09, "C2": 0.0, "C3": 0.09}[c]
                ax.plot(x, y + dodge, color=cols[c], lw=1.8, marker=marks[c], ms=5, mec="white", mew=1.0,
                        label=CRIT_LABEL[c])
            ax.set_title(f"{m}-SAW, scenario {s}", fontsize=8.5)
            ax.set_xticks([-30, -20, -10, 0, 10, 20, 30])
            ax.set_yticks([0, 1, 2, 3])
            ax.set_ylim(-0.3, 3.2)
            _clean(ax, "y")
            if r_i == 1:
                ax.set_xlabel("Change applied to one weight (%)")
            if c_i == 0:
                ax.set_ylabel("Largest rank shift")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.05))
    fig.text(0.5, -0.09, "Lines are offset vertically by 0.09 so that identical values stay visible; shifts are whole ranks.",
             ha="center", fontsize=7.2, color=INK2)
    fig.tight_layout()
    return _save(fig, out_dir, name)


# ---------------------------------------------------------------------------
# Supplementary - paper-1 correction ablation (bump chart)
# ---------------------------------------------------------------------------
def fig_s0_ablation(tables: dict, out_dir: str, name="FigS4_paper1_corrections") -> list:
    ab = tables["E10_corrections_ablation"]
    cities = ["Jakarta", "Surabaya", "Palembang", "Bandung", "Medan"]
    steps = ["S0-a\npaper-1\ndata", "S0-b\nC1 one\nbasis", "S0-c\nC4 BPS\nDKI", "S0-d\nC3 fleet\nremoved",
             "S0-e\nCRITIC\nweights", "S0-f\nEntropy\nweights"]
    fig, ax = plt.subplots(figsize=(7.0, 2.9))
    for c in cities:
        ranks = ab[f"rank_{c}"].to_numpy()
        hi = c == "Jakarta"
        col = BLUE if hi else MUTED
        ax.plot(range(len(steps)), ranks, color=col, lw=2 if hi else 1.3, marker="o", ms=6, mec="white", mew=1.2,
                zorder=3 if hi else 2)
        ax.text(-0.15, ranks[0], c, ha="right", va="center", fontsize=7.6, color=INK if hi else INK2)
        ax.text(len(steps) - 1 + 0.15, ranks[-1], c, ha="left", va="center", fontsize=7.6, color=INK if hi else INK2)
    ax.set_xticks(range(len(steps)))
    ax.set_xticklabels(steps, fontsize=7.4)
    ax.set_yticks(range(1, 6))
    ax.set_ylim(5.5, 0.5)
    ax.set_ylabel("Rank")
    ax.set_xlim(-0.9, len(steps) - 0.1)
    _clean(ax, "y")
    ax.spines["left"].set_visible(False)
    return _save(fig, out_dir, name)


def make_all(tables: dict, ds, out_dir: str) -> list:
    paths = []
    paths += fig_weights(tables, out_dir)
    paths += fig_rank_acceptability(tables, out_dir, "A")
    paths += fig_polarity(tables, out_dir)
    paths += fig_fares(tables, ds, out_dir, "A", ("CRITIC",))
    paths += fig_loo_weights(tables, out_dir)
    paths += fig_sensitivity(tables, out_dir)
    paths += fig_fares(tables, ds, out_dir, "A", ("Entropy",), name="FigS3a_fares_vs_bands_A_Entropy")
    paths += fig_fares(tables, ds, out_dir, "B", ("CRITIC", "Entropy"), name="FigS3b_fares_vs_bands_B")
    paths += fig_s0_ablation(tables, out_dir)
    paths += fig_rank_acceptability(tables, out_dir, "B", name="FigS5_rank_acceptability_B")
    return paths
