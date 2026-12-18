"""PNG charts for the README and the deck."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config  # noqa: E402

P = config.PALETTE
CH_COLORS = dict(zip(config.CHANNELS, P[:4]))
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 10,
    "axes.edgecolor": "#cccccc", "axes.labelcolor": config.TEXT_2, "axes.titleweight": "bold",
    "axes.titlesize": 12, "axes.titlelocation": "left", "axes.titlecolor": config.TEXT,
    "xtick.color": config.TEXT_2, "ytick.color": config.TEXT_2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False,
})


def _save(fig, name):
    config.CHART_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    path = config.CHART_DIR / name
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return str(path)


def actual_vs_fitted(df, holdout_fit):
    n = len(holdout_fit.train_idx)
    m = holdout_fit.metrics
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axvspan(df.week.iloc[n], df.week.iloc[-1], color="#f3f5f8")
    ax.plot(df.week, df.sales, color=config.GREY, lw=1.6, label="Actual sales")
    ax.plot(df.week, holdout_fit.fitted, color=P[0], lw=1.6, label="Model")
    ax.text(df.week.iloc[n + 1], ax.get_ylim()[1], f"  holdout: {m['n_test_weeks']} weeks\n  MAPE {m['mape_test']:.1%}",
            va="top", fontsize=9, color=config.TEXT_2)
    ax.set_ylabel("Weekly sales (HKD k)")
    ax.set_title(f"Model fit: train R\u00b2 {m['r2_train']:.2f}, MAPE {m['mape_train']:.1%}; "
                 f"holdout MAPE {m['mape_test']:.1%}")
    ax.legend(loc="upper left", ncol=2)
    return _save(fig, "actual_vs_fitted.png")


def decomposition(df, fit):
    c = fit.contributions()
    fig, ax = plt.subplots(figsize=(10, 4.6))
    layers = [c["baseline"]] + [c[ch] for ch in config.CHANNELS]
    labels = ["Baseline"] + [config.CHANNEL_LABELS[ch] for ch in config.CHANNELS]
    colors = ["#d5d9de"] + [CH_COLORS[ch] for ch in config.CHANNELS]
    ax.stackplot(df.week, *layers, labels=labels, colors=colors, edgecolor="white", linewidth=0.3)
    ax.plot(df.week, df.sales, color=config.TEXT, lw=0.9, label="Actual sales")
    lo = c["baseline"].min() * 0.85
    ax.set_ylim(lo, None)
    share = 1 - c["baseline"].sum() / c.sum(axis=1).sum()
    ax.set_title(f"Baseline vs promotional uplift: media and promotions drive {share:.1%} of sales")
    ax.set_ylabel("Weekly sales (HKD k, axis starts above zero)")
    ax.legend(loc="upper left", ncol=3, fontsize=8.5)
    return _save(fig, "baseline_vs_uplift.png")


def roi_chart(roi: pd.DataFrame):
    y = np.arange(len(roi))
    fig, ax = plt.subplots(figsize=(8.5, 4))
    ax.barh(y + 0.2, roi.roi, height=0.38, color=P[0], label="Model estimate")
    ax.barh(y - 0.2, roi.true_roi, height=0.38, color=config.GREY, label="True (simulation)")
    for i, (e, t) in enumerate(zip(roi.roi, roi.true_roi)):
        ax.text(e + 0.05, i + 0.2, f"{e:.2f}", va="center", fontsize=8.5, color=config.TEXT)
        ax.text(t + 0.05, i - 0.2, f"{t:.2f}", va="center", fontsize=8.5, color=config.TEXT_2)
    be = 1 / config.GROSS_MARGIN
    ax.axvline(be, color=P[1], ls="--", lw=1)
    ax.text(be - 0.05, -0.55, f"profit break-even: ROI {be:.2f}\nat {config.GROSS_MARGIN:.0%} gross margin",
            fontsize=8, color=config.TEXT_2, va="top", ha="right")
    ax.set_xlim(0, max(roi.roi.max(), roi.true_roi.max(), be) * 1.12)
    ax.set_yticks(y, roi.channel)
    ax.invert_yaxis()
    ax.set_xlabel("Incremental sales per HKD 1 spent (last 52 weeks)")
    ax.set_title("Channel ROI: model estimate vs ground truth")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    return _save(fig, "channel_roi.png")


def response_curves(curves: pd.DataFrame, cur: pd.Series, opt: pd.Series):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
    for ax, ch in zip(axes.ravel(), config.CHANNELS):
        d = curves[curves.channel == ch]
        ax.plot(d.weekly_spend, d.weekly_incremental_sales, color=P[0], lw=2, label="Model")
        ax.plot(d.weekly_spend, d.true_weekly_incremental_sales, color=config.GREY, lw=1.5, ls="--", label="True")
        for x, lab, col in [(cur[ch], "current", config.TEXT), (opt[ch], "optimised", P[1])]:
            yv = np.interp(x, d.weekly_spend, d.weekly_incremental_sales)
            ax.scatter([x], [yv], color=col, zorder=3, s=30)
            ax.annotate(lab, (x, yv), xytext=(6, -13) if lab == "current" else (-6, 7), textcoords="offset points",
                        fontsize=8, color=col, ha="left" if lab == "current" else "right")
        ax.set_title(config.CHANNEL_LABELS[ch], fontsize=10.5)
        ax.set_xlabel("Weekly spend (HKD k)")
        ax.set_ylabel("Weekly sales uplift (HKD k)")
    axes[0, 0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Response curves (steady weekly spend, adstock + Hill saturation)", x=0.01, ha="left",
                 fontweight="bold")
    return _save(fig, "response_curves.png")


def reallocation(spend_mix: pd.DataFrame):
    keep = ["Current mix", "Reallocate, guardrails +/-30%", "Reallocate, wide guardrails (0.25x to 2.5x)"]
    d = spend_mix.set_index("scenario").loc[keep]
    chans = list(d.columns)
    x = np.arange(len(chans))
    fig, ax = plt.subplots(figsize=(9, 4))
    colors = [config.GREY, P[0], P[2]]
    for i, (name, row) in enumerate(d.iterrows()):
        ax.bar(x + (i - 1) * 0.27, row.values, width=0.25, color=colors[i], label=name)
    ax.set_xticks(x, chans)
    ax.set_ylabel("Average weekly spend (HKD k)")
    ax.set_title("Same budget, different mix: optimised weekly spend by channel")
    ax.legend(fontsize=8.5)
    ax.grid(axis="x", visible=False)
    return _save(fig, "budget_reallocation.png")


def frontier(front: pd.DataFrame, scen: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    ax = axes[0]
    ax.plot(front.weekly_budget * 52 / 1e3, front.weekly_incremental_sales * 52 / 1e3, color=P[0], lw=2,
            label="Best mix at each budget (model)")
    ax.plot(front.weekly_budget * 52 / 1e3, front.true_weekly_incremental_sales * 52 / 1e3, color=config.GREY,
            lw=1.5, ls="--", label="Same mixes, true response")
    s0 = scen.iloc[0]
    ax.scatter([s0.annual_spend / 1e3], [s0.annual_incremental_sales / 1e3], color=config.TEXT, zorder=3)
    ax.annotate("current mix", (s0.annual_spend / 1e3, s0.annual_incremental_sales / 1e3), xytext=(6, -12),
                textcoords="offset points", fontsize=8.5)
    ax.set_xlabel("Annual media + promotion budget (HKD m)")
    ax.set_ylabel("Annual incremental sales (HKD m)")
    ax.set_title("Efficient frontier: more budget, diminishing returns")
    ax.legend(loc="lower right", fontsize=8.5)
    ax = axes[1]
    ax.plot(front.weekly_budget * 52 / 1e3, front.weekly_net_profit_after_media * 52 / 1e3, color=P[1], lw=2)
    ax.axhline(0, color=config.TEXT_2, lw=0.8)
    ax.set_xlabel("Annual media + promotion budget (HKD m)")
    ax.set_ylabel("Incremental gross margin minus spend (HKD m)")
    ax.set_title(f"Short-term profit view ({config.GROSS_MARGIN:.0%} gross margin)")
    return _save(fig, "efficient_frontier.png")


def recovery_study(study: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8.5, 4))
    chans = [config.CHANNEL_LABELS[c] for c in config.CHANNELS]
    for i, ch in enumerate(chans):
        d = study[study.channel == ch]
        ax.scatter(d.roi_true, d.roi_est, color=P[i], s=40, label=ch, edgecolor="white", linewidth=1)
    lim = [0, max(study.roi_true.max(), study.roi_est.max()) * 1.1]
    ax.plot(lim, lim, color=config.GREY, ls="--", lw=1)
    ax.text(lim[1] * 0.97, lim[1] * 0.93, "perfect recovery", ha="right", fontsize=8, color=config.TEXT_2)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("True ROI")
    ax.set_ylabel("Estimated ROI")
    n = study.seed.nunique()
    ax.set_title(f"Parameter recovery across {n} independently simulated datasets")
    ax.legend(fontsize=8.5, loc="upper left")
    return _save(fig, "recovery_study.png")
