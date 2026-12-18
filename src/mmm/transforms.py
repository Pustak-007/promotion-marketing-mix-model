"""Media transforms used in marketing mix models."""
from __future__ import annotations

import numpy as np


def geometric_adstock(x: np.ndarray, decay: float) -> np.ndarray:
    """Carry-over effect: a_t = x_t + decay * a_{t-1}.

    A share `decay` of last week's (adstocked) pressure carries into this week, so a burst of
    spending keeps working for several weeks. Total effect of one unit = 1 / (1 - decay).
    """
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    carry = 0.0
    for t, v in enumerate(x):
        carry = v + decay * carry
        out[t] = carry
    return out


def hill(x: np.ndarray, half_sat: float, shape: float) -> np.ndarray:
    """Hill saturation curve in [0, 1): x^S / (x^S + K^S).

    K (half_sat) is the pressure that gives half of the maximum effect; S controls the shape
    (S > 1 is S-shaped with a slow start, S <= 1 is concave with diminishing returns from the start).
    """
    x = np.clip(np.asarray(x, dtype=float), 0, None)
    xs = x ** shape
    return xs / (xs + half_sat ** shape)


def hill_derivative(x: np.ndarray, half_sat: float, shape: float) -> np.ndarray:
    """d hill / d x, used for marginal ROI."""
    x = np.clip(np.asarray(x, dtype=float), 1e-9, None)
    ks = half_sat ** shape
    return shape * ks * x ** (shape - 1) / (x ** shape + ks) ** 2


def steady_state_response(weekly_spend, decay, half_sat, shape, beta):
    """Weekly sales effect of spending the same amount every week (adstock at its steady state)."""
    return beta * hill(np.asarray(weekly_spend, dtype=float) / (1 - decay), half_sat, shape)
