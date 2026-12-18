"""Simulate three years of weekly sales with known channel effects.

Sales (HKD thousands per week) = baseline + sum of channel effects + noise, where

    baseline       = intercept + trend + annual seasonality + Chinese New Year and Christmas lifts
    channel effect = beta_c * hill(adstock(spend_c, decay_c), K_c, S_c)

Spend patterns mimic how a retailer actually buys media: TV in flights, digital always-on,
in-store promotion and price discounts around trading events. The true parameters live in
config.TRUE_PARAMS so the fitted model can be checked against them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .transforms import geometric_adstock, hill

CNY_DATES = ["2023-01-22", "2024-02-10", "2025-01-29"]


def _holiday_flags(weeks: pd.DatetimeIndex):
    cny = np.zeros(len(weeks))
    for d in pd.to_datetime(CNY_DATES):
        # the week of CNY and the week before (stock-up)
        idx = np.where((weeks <= d) & (weeks > d - pd.Timedelta(days=14)))[0]
        cny[idx] = 1
    xmas = ((weeks.month == 12) & (weeks.day >= 15)).astype(float)
    return cny, xmas


def simulate(seed: int = config.SEED, n_weeks: int = config.N_WEEKS) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    weeks = pd.date_range(config.START, periods=n_weeks, freq="7D")
    t = np.arange(n_weeks)
    woy = weeks.isocalendar().week.to_numpy().astype(float)
    cny, xmas = _holiday_flags(weeks)

    # ---- spend patterns (HKD thousands per week) ----
    tv = np.zeros(n_weeks)
    w = int(rng.integers(0, 4))
    while w < n_weeks:
        length = int(rng.integers(3, 6))
        level = rng.uniform(150, 320)
        tv[w:w + length] = level * rng.uniform(0.85, 1.15, len(tv[w:w + length]))
        w += length + int(rng.integers(3, 9))
    # digital: an always-on base plus campaign bursts that sometimes support TV flights
    digital = np.where(rng.random(n_weeks) < 0.25, 0.0, rng.uniform(15, 35, n_weeks))   # some dark weeks
    w = int(rng.integers(0, 6))
    while w < n_weeks:
        length = int(rng.integers(2, 6))
        digital[w:w + length] += rng.uniform(50, 130)
        w += length + int(rng.integers(2, 8))
    digital = digital + 0.05 * tv + rng.normal(0, 5, n_weeks)
    digital = np.clip(digital, 0, None)
    event = np.maximum(cny, xmas)
    promo_weeks = (rng.random(n_weeks) < 0.25) | (event > 0)
    instore = np.where(promo_weeks, rng.uniform(50, 120, n_weeks),
                       np.where(rng.random(n_weeks) < 0.4, 0.0, rng.uniform(8, 30, n_weeks)))
    # price discounts: funded markdowns, partly aligned with in-store events, partly stand-alone
    discount_weeks = (promo_weeks & (rng.random(n_weeks) < 0.45)) | (rng.random(n_weeks) < 0.18)
    discount = np.where(discount_weeks, rng.uniform(60, 260, n_weeks),
                        np.where(rng.random(n_weeks) < 0.3, rng.uniform(10, 60, n_weeks), 0.0))

    spend = {"tv": tv, "digital": digital, "instore_promo": instore, "price_discount": discount}

    # ---- baseline ----
    b = config.TRUE_BASE
    baseline = (b["intercept"] + b["trend_per_week"] * t
                + b["season_amp_cos"] * np.cos(2 * np.pi * woy / 52)
                + b["season_amp_sin"] * np.sin(2 * np.pi * woy / 52)
                + b["cny_lift"] * cny + b["xmas_lift"] * xmas)

    df = pd.DataFrame({"week": weeks, "cny": cny, "xmas": xmas})
    effects = {}
    for ch, p in config.TRUE_PARAMS.items():
        df[f"spend_{ch}"] = spend[ch].round(2)
        effects[ch] = p["beta"] * hill(geometric_adstock(spend[ch], p["decay"]), p["half_sat"], p["shape"])
    noise = rng.normal(0, b["noise_sd"], n_weeks)
    df["sales"] = (baseline + sum(effects.values()) + noise).round(2)
    # true decomposition, kept separately for validation only
    df["true_baseline"] = baseline.round(2)
    for ch in config.CHANNELS:
        df[f"true_effect_{ch}"] = effects[ch].round(2)
    return df
