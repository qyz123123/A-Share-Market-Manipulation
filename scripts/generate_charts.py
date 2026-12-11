"""
Generate minimalist, publication-ready charts for the Langdi Group pilot study.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"
CHART_DIR = BASE_DIR / "charts"
CHART_DIR.mkdir(parents=True, exist_ok=True)

# Global minimalist styling
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "semibold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
    "grid.color": "#E5E7EB",
    "grid.linewidth": 0.6,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

C_LANGDI = "#1D4ED8"   # crisp blue
C_JINHAI = "#D97706"   # muted amber
C_CHUNLAN = "#6B7280"  # neutral slate gray
C_ACCENT = "#0F766E"   # muted teal
C_RED = "#B91C1C"      # restrained crimson


def fig1_market_adjusted_price():
    ld = pd.read_csv(DATA_DIR / "langdi_study_window.csv", parse_dates=["date"])
    jh = pd.read_csv(DATA_DIR / "jinhai_study_window.csv", parse_dates=["date"])

    fig, ax = plt.subplots(figsize=(8.2, 4.2), dpi=300)

    # Subtle stage shading
    stages = [
        ("2019-11-04", "2020-01-23", "#F3F4F6", "Accumulation"),
        ("2020-02-03", "2020-02-14", "#DBEAFE", "Markup"),
        ("2020-02-17", "2020-04-07", "#FEF3C7", "Distribution"),
    ]
    for s, e, color, label in stages:
        s_dt, e_dt = pd.Timestamp(s), pd.Timestamp(e)
        ax.axvspan(s_dt, e_dt, color=color, alpha=0.55, zorder=0)

    ax.axhline(100, color="#9CA3AF", linestyle="--", linewidth=0.8, zorder=1)
    ax.plot(ld["date"], ld["mkt_adj_price"], color=C_LANGDI, linewidth=2.0, label="Langdi (603726)", zorder=4)
    ax.plot(jh["date"], jh["mkt_adj_price"], color=C_JINHAI, linewidth=1.5, linestyle="-.", label="Jinhai (603311)", zorder=3)

    # Minimal stage headings at top
    ax.set_ylim(75, 275)
    for s, e, _, label in stages:
        mid = pd.Timestamp(s) + (pd.Timestamp(e) - pd.Timestamp(s)) / 2
        ax.text(mid, 266, label, ha="center", va="top", fontsize=8.5, color="#374151")

    ax.set_title("Market-Adjusted Price Across CSRC Stages", pad=12, loc="left")
    ax.set_ylabel("Indexed Price (Day 1 = 100)")
    ax.yaxis.grid(True, zorder=0)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.90))

    fig.tight_layout()
    fig.savefig(CHART_DIR / "fig1_market_adjusted_price.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig2_amihud_sensitivity():
    summary = json.loads((OUT_DIR / "pilot_summary.json").read_text())
    ld_res = summary["stage_results"]["Langdi (603726)"]

    order = ["pre", "accumulation", "markup", "distribution", "post"]
    labels = ["Pre", "Accum.", "Markup", "Distrib.", "Post"]

    mean_all = [ld_res[w]["amihud_mean"] for w in order]
    med_all = [ld_res[w]["amihud_median"] for w in order]
    mean_nolim = [ld_res[w]["amihud_mean_filt"] for w in order]

    x = np.arange(len(order))
    width = 0.25

    fig, ax = plt.subplots(figsize=(7.6, 4.0), dpi=300)
    b1 = ax.bar(x - width, mean_all, width, color=C_RED, alpha=0.85, label="Mean (all days)")
    b2 = ax.bar(x, med_all, width, color=C_LANGDI, alpha=0.9, label="Median (all days)")
    b3 = ax.bar(x + width, mean_nolim, width, color=C_ACCENT, alpha=0.85, label="Mean (excl. limit days)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.004,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#374151",
            )

    ax.set_title("Langdi Amihud Illiquidity by Specification", pad=12, loc="left")
    ax.set_ylabel("Amihud (×10⁻⁸ / RMB)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 0.245)
    ax.yaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")

    fig.tight_layout()
    fig.savefig(CHART_DIR / "fig2_amihud_sensitivity.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig3_adjustment_distortion():
    ld_u = pd.read_csv(DATA_DIR / "langdi_study_window.csv", parse_dates=["date"])
    ld_q = pd.read_csv(DATA_DIR / "langdi_603726_qfq.csv", parse_dates=["date"])
    # Merge window column onto qfq
    ld_q = ld_q.merge(ld_u[["date", "window"]], on="date", how="inner")

    summary = json.loads((OUT_DIR / "pilot_summary.json").read_text())
    s6 = summary["step6"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.8), dpi=300)

    # Panel A: Price baseline comparison
    p_labels = ["Pre-Manip.\n(Unadj.)", "Pre-Manip.\n(qfq)", "CSRC\nAvg. Buy", "CSRC\nAvg. Sell"]
    p_vals = [s6["pre_mean_unadj"], s6["pre_mean_qfq"], s6["gross_buy"], s6["gross_sell"]]
    p_colors = [C_CHUNLAN, C_RED, C_ACCENT, C_LANGDI]

    bars = ax1.bar(p_labels, p_vals, width=0.55, color=p_colors, alpha=0.88)
    for bar in bars:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.35, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5, color="#374151")
    ax1.set_title("Price Benchmark Comparison", pad=10, loc="left")
    ax1.set_ylabel("RMB / Share")
    ax1.set_ylim(0, 20.5)
    ax1.yaxis.grid(True)
    ax1.set_axisbelow(True)

    # Panel B: Mean Amihud Unadjusted vs qfq
    order = ["pre", "accumulation", "markup", "distribution", "post"]
    labels = ["Pre", "Accum.", "Markup", "Distrib.", "Post"]
    u_ami = [ld_u[ld_u["window"] == w]["amihud_1e8"].mean() for w in order]
    q_ami = [ld_q[ld_q["window"] == w]["amihud_1e8"].mean() for w in order]

    x = np.arange(len(order))
    w = 0.34
    ax2.bar(x - w / 2, u_ami, w, color=C_LANGDI, alpha=0.88, label="Unadjusted")
    ax2.bar(x + w / 2, q_ami, w, color=C_RED, alpha=0.82, label="Forward-adj. (qfq)")

    ax2.set_title("Mean Amihud (Unadjusted vs. qfq)", pad=10, loc="left")
    ax2.set_ylabel("Amihud (×10⁻⁸ / RMB)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, 0.275)
    ax2.yaxis.grid(True)
    ax2.set_axisbelow(True)
    ax2.legend(frameon=False, loc="upper left")

    fig.tight_layout(w_pad=2.4)
    fig.savefig(CHART_DIR / "fig3_adjustment_distortion.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig4_stage_comparison():
    summary = json.loads((OUT_DIR / "pilot_summary.json").read_text())
    ld = summary["stage_results"]["Langdi (603726)"]
    jh = summary["stage_results"]["Jinhai L2 (603311)"]

    order = ["pre", "accumulation", "markup", "distribution", "post"]
    labels = ["Pre", "Accum.", "Markup", "Distrib.", "Post"]
    x = np.arange(len(order))
    w = 0.34
    gap = 0.025

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.4, 3.9), dpi=300)

    # Panel 1: Market-Adjusted Price (Mean bars + End markers)
    ld_pm = [ld[k]["mkt_adj_mean"] for k in order]
    jh_pm = [jh[k]["mkt_adj_mean"] for k in order]
    ld_pe = [ld[k]["mkt_adj_end"] for k in order]
    jh_pe = [jh[k]["mkt_adj_end"] for k in order]

    ax1.axhline(100, color="#9CA3AF", linestyle="--", linewidth=0.8, zorder=1)
    h_ld = ax1.bar(x - w / 2 - gap / 2, ld_pm, w, color=C_LANGDI, alpha=0.88, label="Langdi (603726)", zorder=2)
    h_jh = ax1.bar(x + w / 2 + gap / 2, jh_pm, w, color=C_JINHAI, alpha=0.85, label="Jinhai (603311)", zorder=2)
    h_end = ax1.scatter(x - w / 2 - gap / 2, ld_pe, color="white", edgecolor="#1E3A8A", linewidth=1.3, s=26, zorder=4, label="Stage end")
    ax1.scatter(x + w / 2 + gap / 2, jh_pe, color="white", edgecolor="#92400E", linewidth=1.3, s=26, zorder=4)
    ax1.set_title("Market-Adjusted Price", pad=10, loc="left")
    ax1.set_ylabel("Indexed (Day 1 = 100)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 245)
    ax1.yaxis.grid(True, zorder=0)
    ax1.set_axisbelow(True)

    # Panel 2: Mean Turnover (%)
    ld_t = [ld[k]["turnover_mean"] for k in order]
    jh_t = [jh[k]["turnover_mean"] for k in order]
    b1 = ax2.bar(x - w / 2 - gap / 2, ld_t, w, color=C_LANGDI, alpha=0.88)
    b2 = ax2.bar(x + w / 2 + gap / 2, jh_t, w, color=C_JINHAI, alpha=0.85)
    for bar in b1:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2 - 0.02, h + 0.12, f"{h:.2f}", ha="center", va="bottom", fontsize=7.3, color="#374151")
    for bar in b2:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2 + 0.02, h + 0.12, f"{h:.2f}", ha="center", va="bottom", fontsize=7.3, color="#374151")
    ax2.set_title("Mean Turnover", pad=10, loc="left")
    ax2.set_ylabel("Daily Turnover (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, 7.6)
    ax2.yaxis.grid(True, zorder=0)
    ax2.set_axisbelow(True)

    # Panel 3: Median Amihud (x10^-8 / RMB)
    ld_a = [ld[k]["amihud_median"] for k in order]
    jh_a = [jh[k]["amihud_median"] for k in order]
    b3 = ax3.bar(x - w / 2 - gap / 2, ld_a, w, color=C_LANGDI, alpha=0.88)
    b4 = ax3.bar(x + w / 2 + gap / 2, jh_a, w, color=C_JINHAI, alpha=0.85)
    for bar in b3:
        h = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width() / 2 - 0.04, h + 0.0025, f"{h:.3f}", ha="center", va="bottom", fontsize=6.9, color="#374151")
    for bar in b4:
        h = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width() / 2 + 0.04, h + 0.0025, f"{h:.3f}", ha="center", va="bottom", fontsize=6.9, color="#374151")
    ax3.set_title("Median Amihud", pad=10, loc="left")
    ax3.set_ylabel("Amihud (×10⁻⁸ / RMB)")
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels)
    ax3.set_ylim(0, 0.13)
    ax3.yaxis.grid(True, zorder=0)
    ax3.set_axisbelow(True)

    fig.legend(
        [h_ld, h_jh, h_end],
        ["Langdi (603726)", "Jinhai (603311)", "Stage end"],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=3,
        frameon=False,
        fontsize=9.5,
    )

    fig.tight_layout(rect=[0, 0, 1, 0.94], w_pad=2.4)
    fig.savefig(CHART_DIR / "fig4_stage_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig1_market_adjusted_price()
    fig2_amihud_sensitivity()
    fig3_adjustment_distortion()
    fig4_stage_comparison()
    print("Generated 4 minimalist charts in charts/")
