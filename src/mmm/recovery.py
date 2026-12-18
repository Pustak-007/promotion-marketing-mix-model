"""Re-simulate the data with different seeds and check how well the model recovers the truth."""
from __future__ import annotations

import pandas as pd

from . import config
from .model import fit_mmm
from .simulate import simulate


def recovery_study(seeds=(1, 2, 3, 4, 5), maxiter: int = 300) -> pd.DataFrame:
    rows = []
    for seed in seeds:
        df = simulate(seed=seed)
        fit = fit_mmm(df, maxiter=maxiter)
        contrib = fit.contributions()
        for ch in config.CHANNELS:
            spend = df[f"spend_{ch}"].sum()
            rows.append({"seed": seed, "channel": config.CHANNEL_LABELS[ch],
                         "decay_est": fit.params[ch].decay, "decay_true": config.TRUE_PARAMS[ch]["decay"],
                         "roi_est": contrib[ch].sum() / spend, "roi_true": df[f"true_effect_{ch}"].sum() / spend,
                         "r2": fit.metrics["r2_train"]})
    out = pd.DataFrame(rows)
    out["roi_error"] = out.roi_est / out.roi_true - 1
    return out


def summarise(study: pd.DataFrame) -> pd.DataFrame:
    g = study.groupby("channel", sort=False)
    return pd.DataFrame({
        "mean_true_roi": g.roi_true.mean(),
        "mean_est_roi": g.roi_est.mean(),
        "mean_abs_roi_error": g.roi_error.apply(lambda s: s.abs().mean()),
        "worst_roi_error": g.roi_error.apply(lambda s: s.loc[s.abs().idxmax()]),
        "mean_abs_decay_error": (study.decay_est - study.decay_true).abs().groupby(study.channel, sort=False).mean(),
    }).reset_index()
