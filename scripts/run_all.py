"""End-to-end pipeline: simulate -> fit (holdout + full) -> ROI, recovery, optimisation -> Excel, charts, deck.

Usage:  python scripts/run_all.py            (about 1 minute)
        python scripts/recovery_study.py     (optional, about 2 minutes; adds the multi-seed check)
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from mmm import analysis, charts, config  # noqa: E402
from mmm.model import fit_mmm  # noqa: E402
from mmm.recovery import summarise  # noqa: E402
from mmm.report import build_deck, build_excel, coefficient_table  # noqa: E402
from mmm.simulate import simulate  # noqa: E402


def main():
    t0 = time.time()
    df = simulate()
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    model_cols = ["week", "sales", "cny", "xmas"] + [f"spend_{c}" for c in config.CHANNELS]
    df[model_cols].to_csv(config.DATA_DIR / "weekly_sales_media.csv", index=False)
    df[["week", "true_baseline"] + [f"true_effect_{c}" for c in config.CHANNELS]].to_csv(
        config.DATA_DIR / "ground_truth_effects.csv", index=False)

    print("fitting on the first 130 weeks (holdout check) ...")
    holdout_fit = fit_mmm(df, train_weeks=config.N_WEEKS - config.TEST_WEEKS)
    print("   ", {k: round(v, 4) for k, v in holdout_fit.metrics.items()})
    print("fitting on all 156 weeks ...")
    fit = fit_mmm(df)
    print("   ", {k: round(v, 4) for k, v in fit.metrics.items()})

    contrib = fit.contributions()
    uplift_share = 1 - contrib["baseline"].sum() / contrib.sum(axis=1).sum()
    roi = analysis.roi_table(df, fit)
    recovery = analysis.recovery_table(df, fit)
    curves = analysis.response_curves(fit, df)
    scenarios, spend_mix = analysis.budget_scenarios(fit, df)
    frontier = analysis.efficient_frontier(fit, df)
    study_path = config.OUT_DIR / "recovery_study.csv"
    study = pd.read_csv(study_path) if study_path.exists() else None

    r = dict(df=df, fit=fit, holdout_fit=holdout_fit, roi=roi, recovery=recovery, curves=curves,
             scenarios=scenarios, spend_mix=spend_mix, frontier=frontier, uplift_share=uplift_share,
             study_summary=summarise(study) if study is not None else None)

    pd.set_option("display.width", 200)
    print(roi.round(3).to_string(index=False))
    print(recovery.round(3).to_string(index=False))
    print(scenarios[["scenario", "annual_spend", "annual_incremental_sales", "sales_change_vs_current",
                     "true_sales_change_vs_current", "annual_net_profit_after_media"]].round(3).to_string(index=False))

    cur = analysis.current_weekly_spend(df)
    opt = spend_mix.set_index("scenario").loc["Reallocate, guardrails +/-30%"]
    opt.index = config.CHANNELS
    paths = [charts.actual_vs_fitted(df, holdout_fit), charts.decomposition(df, fit), charts.roi_chart(roi),
             charts.response_curves(curves, cur, opt), charts.reallocation(spend_mix),
             charts.frontier(frontier, scenarios)]
    if study is not None:
        paths.append(charts.recovery_study(study))
    print("charts:", *paths, sep="\n    ")
    print("excel:", build_excel(r))
    print("deck:", build_deck(r))
    for name, d in [("channel_roi", roi), ("parameter_recovery", recovery), ("budget_scenarios", scenarios),
                    ("coefficients", coefficient_table(fit))]:
        d.to_csv(config.OUT_DIR / f"{name}.csv", index=False)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
