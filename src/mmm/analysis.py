"""ROI, response curves, parameter recovery and budget optimisation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from . import config
from .model import MMMFit
from .transforms import hill_derivative, steady_state_response


def _p(fit_or_true, ch):
    if isinstance(fit_or_true, MMMFit):
        p = fit_or_true.params[ch]
        return p.decay, p.half_sat, p.shape, p.beta
    p = config.TRUE_PARAMS[ch]
    return p["decay"], p["half_sat"], p["shape"], p["beta"]


def current_weekly_spend(df: pd.DataFrame, last_n: int = 52) -> pd.Series:
    return pd.Series({ch: df[f"spend_{ch}"].iloc[-last_n:].mean() for ch in config.CHANNELS})


def marginal_roi(params, ch, weekly_spend) -> float:
    """Extra weekly sales from one more HKD of steady weekly spend."""
    decay, k, s, beta = params
    a = weekly_spend / (1 - decay)
    return float(beta * hill_derivative(a, k, s) / (1 - decay))


def roi_table(df: pd.DataFrame, fit: MMMFit, last_n: int = 52) -> pd.DataFrame:
    """Channel ROI over the last `last_n` weeks, estimated vs true."""
    contrib = fit.contributions().iloc[-last_n:]
    cur = current_weekly_spend(df, last_n)
    rows = []
    for ch in config.CHANNELS:
        spend = df[f"spend_{ch}"].iloc[-last_n:].sum()
        est = contrib[ch].sum()
        true = df[f"true_effect_{ch}"].iloc[-last_n:].sum()
        rows.append({
            "channel": config.CHANNEL_LABELS[ch],
            "spend": spend,
            "incremental_sales": est,
            "share_of_sales": est / df["sales"].iloc[-last_n:].sum(),
            "roi": est / spend,
            "profit_roi": est * config.GROSS_MARGIN / spend - 1,
            "marginal_roi": marginal_roi(_p(fit, ch), ch, cur[ch]),
            "true_roi": true / spend,
            "true_marginal_roi": marginal_roi(_p("true", ch), ch, cur[ch]),
        })
    return pd.DataFrame(rows)


def recovery_table(df: pd.DataFrame, fit: MMMFit) -> pd.DataFrame:
    """Compare fitted transform parameters and total contributions with the simulation's truth."""
    contrib = fit.contributions()
    rows = []
    for ch in config.CHANNELS:
        p, t = fit.params[ch], config.TRUE_PARAMS[ch]
        est, true = contrib[ch].sum(), df[f"true_effect_{ch}"].sum()
        spend = df[f"spend_{ch}"].sum()
        rows.append({"channel": config.CHANNEL_LABELS[ch],
                     "decay_est": p.decay, "decay_true": t["decay"],
                     "half_sat_est": p.half_sat, "half_sat_true": t["half_sat"],
                     "shape_est": p.shape, "shape_true": t["shape"],
                     "beta_est": p.beta, "beta_true": t["beta"],
                     "contribution_est": est, "contribution_true": true,
                     "contribution_error": est / true - 1,
                     "roi_est": est / spend, "roi_true": true / spend})
    base_est = contrib["baseline"].sum()
    base_true = df["true_baseline"].sum()
    rows.append({"channel": "Baseline", "contribution_est": base_est, "contribution_true": base_true,
                 "contribution_error": base_est / base_true - 1})
    return pd.DataFrame(rows)


def response_curves(fit: MMMFit, df: pd.DataFrame, max_mult: float = 3.0, n: int = 61) -> pd.DataFrame:
    cur = current_weekly_spend(df)
    rows = []
    for ch in config.CHANNELS:
        grid = np.linspace(0, max_mult * cur[ch], n)
        d, k, s, b = _p(fit, ch)
        td, tk, ts, tb = _p("true", ch)
        for x in grid:
            rows.append({"channel": ch, "weekly_spend": x,
                         "weekly_incremental_sales": float(steady_state_response(x, d, k, s, b)),
                         "true_weekly_incremental_sales": float(steady_state_response(x, td, tk, ts, tb))})
    return pd.DataFrame(rows)


def _total_response(x, params_list):
    return sum(float(steady_state_response(xi, *p)) for xi, p in zip(x, params_list))


def optimise(params_list, budget, lower, upper, objective="sales", n_starts=12, seed=0):
    """Maximise weekly incremental sales (or gross profit) for a weekly budget.

    objective="sales":  maximise sum response, subject to sum(spend) == budget
    objective="profit": maximise GM * sum response - sum(spend), budget free (only bounds apply)
    """
    rng = np.random.default_rng(seed)
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)

    if objective == "sales":
        f = lambda x: -_total_response(x, params_list)  # noqa: E731
        cons = [{"type": "eq", "fun": lambda x: np.sum(x) - budget}]
    else:
        f = lambda x: -(config.GROSS_MARGIN * _total_response(x, params_list) - np.sum(x))  # noqa: E731
        cons = []
    best = None
    for i in range(n_starts):
        x0 = lower + rng.random(len(lower)) * (upper - lower)
        if objective == "sales":
            x0 = np.clip(x0 * budget / x0.sum(), lower, upper)
        r = minimize(f, x0, method="SLSQP", bounds=list(zip(lower, upper)), constraints=cons,
                     options={"maxiter": 500, "ftol": 1e-10})
        if r.success and (best is None or r.fun < best.fun):
            best = r
    if best is None:
        raise RuntimeError("optimiser did not converge")
    return best.x


def budget_scenarios(fit: MMMFit, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare the current mix with optimised allocations. Returns (summary, spend by channel)."""
    cur = current_weekly_spend(df).to_numpy()
    budget = cur.sum()
    est = [_p(fit, ch) for ch in config.CHANNELS]
    true = [_p("true", ch) for ch in config.CHANNELS]
    scen = {
        "Current mix": cur,
        "Reallocate, guardrails +/-30%": optimise(est, budget, 0.7 * cur, 1.3 * cur),
        "Reallocate, wide guardrails (0.25x to 2.5x)": optimise(est, budget, 0.25 * cur, 2.5 * cur),
        "Budget -20%, optimised": optimise(est, 0.8 * budget, 0.5 * cur, 2.0 * cur),
        "Budget +20%, optimised": optimise(est, 1.2 * budget, 0.5 * cur, 2.0 * cur),
        "Profit-maximising budget": optimise(est, None, 0.0 * cur, 3.0 * cur, objective="profit"),
    }
    base_sales = _total_response(cur, est)
    rows, spend_rows = [], []
    for name, x in scen.items():
        sales = _total_response(x, est)
        true_sales = _total_response(x, true)
        rows.append({
            "scenario": name,
            "weekly_budget": x.sum(),
            "weekly_incremental_sales": sales,
            "annual_incremental_sales": 52 * sales,
            "annual_spend": 52 * x.sum(),
            "annual_incremental_gross_margin": 52 * sales * config.GROSS_MARGIN,
            "annual_net_profit_after_media": 52 * (sales * config.GROSS_MARGIN - x.sum()),
            "sales_roi": sales / x.sum(),
            "sales_change_vs_current": sales / base_sales - 1,
            "true_weekly_incremental_sales": true_sales,
        })
        spend_rows.append({"scenario": name, **{config.CHANNEL_LABELS[c]: v for c, v in zip(config.CHANNELS, x)}})
    summary = pd.DataFrame(rows)
    cur_true = summary.loc[0, "true_weekly_incremental_sales"]
    summary["true_sales_change_vs_current"] = summary["true_weekly_incremental_sales"] / cur_true - 1
    return summary, pd.DataFrame(spend_rows)


def efficient_frontier(fit: MMMFit, df: pd.DataFrame, mults=np.round(np.arange(0.2, 2.01, 0.1), 2)) -> pd.DataFrame:
    """Best achievable weekly incremental sales for a range of total budgets (wide guardrails)."""
    cur = current_weekly_spend(df).to_numpy()
    est = [_p(fit, ch) for ch in config.CHANNELS]
    true = [_p("true", ch) for ch in config.CHANNELS]
    rows = []
    for m in mults:
        x = optimise(est, m * cur.sum(), 0.0 * cur, 3.0 * cur, n_starts=8)
        sales = _total_response(x, est)
        rows.append({"budget_multiple": m, "weekly_budget": x.sum(), "weekly_incremental_sales": sales,
                     "weekly_net_profit_after_media": sales * config.GROSS_MARGIN - x.sum(),
                     "true_weekly_incremental_sales": _total_response(x, true),
                     **{f"spend_{c}": v for c, v in zip(config.CHANNELS, x)}})
    return pd.DataFrame(rows)
