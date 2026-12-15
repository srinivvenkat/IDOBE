"""Hubverse-style quantile forecasts and their scores.

WIS follows Bracher et al. (2021), the form given in the writeup:

    WIS = 1/(K + 1/2) * ( 1/2 |y - m| + sum_k alpha_k/2 * IS_alpha_k )
    IS_alpha = (u - l) + 2/alpha (l - y) 1(y < l) + 2/alpha (y - u) 1(y > u)

with the 23 hub quantile levels (K = 11 central intervals plus the median). This equals the sum of the
pinball losses of the 23 quantiles divided by K + 1/2, which tests/test_scoring.py checks.

Note on IDOBE v1 code (baselines/ on main): the statistical and RNN pipelines set ``alpha = hi_q - lo_q``,
which is the interval's coverage (1 - alpha), and average unweighted interval scores with the absolute
error over K + 1 terms; several neural notebooks report only the median's absolute error as "WIS". v1
numbers are therefore not comparable with the scores here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

QUANTILES = np.array([0.01, 0.025] + [round(0.05 * i, 2) for i in range(1, 20)] + [0.975, 0.99])
ALPHAS = np.round(2 * QUANTILES[:11], 3)     # 0.02, 0.05, 0.1, ..., 0.9
K = len(ALPHAS)
NWIS_EPS = 1e-6
NWIS_MIN_FRAC = 0.1    # NWIS only for targets >= 10% of the outbreak row's maximum


def tidy_quantiles(q: np.ndarray) -> np.ndarray:
    """Clip at zero and sort along the last axis, so quantiles never cross."""
    return np.sort(np.clip(q, 0, None), axis=-1)


def wis(q: np.ndarray, y: np.ndarray) -> np.ndarray:
    """q: (..., 23) quantiles at QUANTILES; y: (...). Returns WIS with shape (...)."""
    y = np.asarray(y, float)[..., None]
    lo, hi, med = q[..., :K], q[..., ::-1][..., :K], q[..., K]
    a = ALPHAS
    iscore = (hi - lo) + 2 / a * np.clip(lo - y, 0, None) + 2 / a * np.clip(y - hi, 0, None)
    return (0.5 * np.abs(y[..., 0] - med) + (a / 2 * iscore).sum(-1)) / (K + 0.5)


def pinball_wis(q: np.ndarray, y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, float)[..., None]
    loss = ((y < q).astype(float) - QUANTILES) * (q - y)
    return loss.sum(-1) / (K + 0.5)


def coverage(q: np.ndarray, y: np.ndarray, level: float) -> np.ndarray:
    lo_t, hi_t = round((1 - level) / 2, 3), round(1 - (1 - level) / 2, 3)
    i, j = int(np.argmin(abs(QUANTILES - lo_t))), int(np.argmin(abs(QUANTILES - hi_t)))
    return ((q[..., i] <= y) & (y <= q[..., j])).astype(float)


def bias(q: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Quantile bias in [-1, 1]: 1 - 2 tau, with tau the level of the nearest quantile on y's side of the
    median (levels 0 and 1 stand for -inf and +inf), so y below every quantile gives 1 and above gives -1."""
    taus = np.concatenate([[0.0], QUANTILES, [1.0]])
    qq = np.concatenate([np.full(q.shape[:-1] + (1,), -np.inf), q, np.full(q.shape[:-1] + (1,), np.inf)], -1)
    y = np.asarray(y, float)
    med = q[..., K]
    below = 1 - 2 * np.max(np.where(qq <= y[..., None], taus, -np.inf), -1)
    above = 1 - 2 * np.min(np.where(qq >= y[..., None], taus, np.inf), -1)
    return np.where(y < med, below, np.where(y > med, above, 0.0))


def to_hubverse(model_id: str, uid: np.ndarray, origin_date: np.ndarray, horizon: np.ndarray,
                q: np.ndarray) -> pd.DataFrame:
    """Long hubverse model-output rows: one per (outbreak, origin, horizon, quantile).

    ``unique_id`` plays the role of the hub's ``location`` (task id), ``reference_date`` is the forecast
    origin week and ``target_end_date`` = reference_date + 7 * horizon.
    """
    n, nq = q.shape
    ref = pd.to_datetime(np.repeat(origin_date, nq))
    hz = np.repeat(horizon, nq)
    return pd.DataFrame({
        "model_id": model_id, "unique_id": np.repeat(uid, nq), "reference_date": ref,
        "horizon": hz, "target_end_date": ref + pd.to_timedelta(7 * hz, "D"),
        "output_type": "quantile", "output_type_id": np.tile(QUANTILES, n), "value": q.ravel(),
    })
