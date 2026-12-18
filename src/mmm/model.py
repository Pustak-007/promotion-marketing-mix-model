"""Fit the marketing mix model.

Model:
    sales_t = b0 + b1*trend + seasonality (2 Fourier pairs) + b_cny*CNY + b_xmas*Xmas
              + sum_c beta_c * hill(adstock(spend_c, decay_c), K_c, S_c) + e_t

The transform parameters (decay, K, S per channel) are non-linear, the rest is linear. For any
candidate transform parameters the linear part is solved exactly by least squares, so the search
only runs over the 12 transform parameters (variable projection). The search uses SciPy's
differential evolution (a global optimiser) because the error surface has local minima.
The final linear model is refitted with statsmodels OLS and Newey-West (HAC) standard errors.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import differential_evolution

from . import config
from .transforms import geometric_adstock, hill

BASE_COLS = ["const", "trend", "cos1", "sin1", "cos2", "sin2", "cny", "xmas"]


def base_features(df: pd.DataFrame) -> pd.DataFrame:
    woy = df["week"].dt.isocalendar().week.to_numpy().astype(float)
    t = np.arange(len(df), dtype=float)
    return pd.DataFrame({
        "const": 1.0,
        "trend": t,
        "cos1": np.cos(2 * np.pi * woy / 52), "sin1": np.sin(2 * np.pi * woy / 52),
        "cos2": np.cos(4 * np.pi * woy / 52), "sin2": np.sin(4 * np.pi * woy / 52),
        "cny": df["cny"].to_numpy(), "xmas": df["xmas"].to_numpy(),
    }, index=df.index)


@dataclass
class ChannelParams:
    decay: float
    half_sat: float
    shape: float
    beta: float = np.nan


@dataclass
class MMMFit:
    params: dict[str, ChannelParams]
    ols: object                       # statsmodels results
    X: pd.DataFrame
    fitted: pd.Series
    train_idx: np.ndarray
    metrics: dict = field(default_factory=dict)

    def contributions(self) -> pd.DataFrame:
        """Weekly decomposition: baseline plus one column per channel (HKD thousands)."""
        coef = self.ols.params
        out = pd.DataFrame(index=self.X.index)
        out["baseline"] = self.X[BASE_COLS] @ coef[BASE_COLS]
        for ch in config.CHANNELS:
            out[ch] = self.X[f"m_{ch}"] * coef[f"m_{ch}"]
        return out


def media_features(df: pd.DataFrame, theta: np.ndarray, scale: dict[str, float]) -> pd.DataFrame:
    cols = {}
    for i, ch in enumerate(config.CHANNELS):
        decay, k_mult, shape = theta[3 * i: 3 * i + 3]
        ad = geometric_adstock(df[f"spend_{ch}"].to_numpy(), decay)
        # K is a multiple of the mean adstocked spend: mean spend / (1 - decay)
        cols[f"m_{ch}"] = hill(ad, k_mult * scale[ch] / (1 - decay), shape)
    return pd.DataFrame(cols, index=df.index)


def _scales(df: pd.DataFrame) -> dict[str, float]:
    # average weekly spend per channel; keeps the search for K scale-free
    return {ch: float(df[f"spend_{ch}"].mean()) for ch in config.CHANNELS}


def fit_mmm(df: pd.DataFrame, train_weeks: int | None = None, seed: int = 0, maxiter: int = 300) -> MMMFit:
    n = len(df) if train_weeks is None else train_weeks
    train_idx = np.arange(n)
    base = base_features(df).to_numpy()
    y = df["sales"].to_numpy()
    scale = _scales(df.iloc[:n])
    b = config.BOUNDS
    bounds = [b["decay"], b["half_sat_mult"], b["shape"]] * len(config.CHANNELS)

    def sse(theta):
        Xm = media_features(df, theta, scale).to_numpy()
        X = np.hstack([base, Xm])[:n]
        coef, *_ = np.linalg.lstsq(X, y[:n], rcond=None)
        resid = y[:n] - X @ coef
        penalty = 1e6 * np.sum(np.minimum(coef[-len(config.CHANNELS):], 0) ** 2)   # media effects must be >= 0
        return float(resid @ resid) + penalty

    res = differential_evolution(sse, bounds, seed=seed, maxiter=maxiter, popsize=20, tol=1e-8,
                                 polish=True, updating="deferred", workers=1)
    theta = res.x
    X = pd.concat([base_features(df), media_features(df, theta, scale)], axis=1)
    ols = sm.OLS(y[:n], X.iloc[:n]).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    params = {}
    for i, ch in enumerate(config.CHANNELS):
        decay, k_mult, shape = theta[3 * i: 3 * i + 3]
        params[ch] = ChannelParams(decay=float(decay), half_sat=float(k_mult * scale[ch] / (1 - decay)), shape=float(shape),
                                   beta=float(ols.params[f"m_{ch}"]))
    fitted = pd.Series(X.to_numpy() @ ols.params.to_numpy(), index=df.index, name="fitted")
    fit = MMMFit(params=params, ols=ols, X=X, fitted=fitted, train_idx=train_idx)
    fit.metrics = evaluate(df, fit, n)
    fit.metrics["optimizer_sse"] = float(res.fun)
    return fit


def mape(a, f) -> float:
    a, f = np.asarray(a), np.asarray(f)
    return float(np.mean(np.abs(a - f) / np.abs(a)))


def evaluate(df: pd.DataFrame, fit: MMMFit, n_train: int) -> dict:
    y = df["sales"].to_numpy()
    f = fit.fitted.to_numpy()
    resid = y[:n_train] - f[:n_train]
    m = {
        "n_train_weeks": n_train,
        "r2_train": float(fit.ols.rsquared),
        "adj_r2_train": float(fit.ols.rsquared_adj),
        "mape_train": mape(y[:n_train], f[:n_train]),
        "durbin_watson": float(np.sum(np.diff(resid) ** 2) / np.sum(resid ** 2)),
    }
    if n_train < len(df):
        m["n_test_weeks"] = len(df) - n_train
        m["mape_test"] = mape(y[n_train:], f[n_train:])
        m["r2_test"] = float(1 - np.sum((y[n_train:] - f[n_train:]) ** 2) / np.sum((y[n_train:] - y[n_train:].mean()) ** 2))
    return m
