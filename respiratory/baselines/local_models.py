"""Local track: models fit on each outbreak's own history at every forecast origin (expanding window).

Each function takes a list of histories (1-d arrays, oldest first) and returns quantiles with shape
(n, H, 23) at scoring.QUANTILES.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .data import H
from .scoring import QUANTILES, tidy_quantiles

N_SAMPLES = 2000


# ---------------------------------------------------------------- persistence
def persistence(hist: list[np.ndarray], seed: int = 1) -> np.ndarray:
    """Last value carried forward; spread from bootstrapped one-week changes of the history, symmetrised
    (the FluSight/COVID hub baseline construction), summed over the horizon."""
    rng = np.random.default_rng(seed)
    out = np.empty((len(hist), H, len(QUANTILES)))
    for i, x in enumerate(hist):
        d = np.diff(x)
        d = np.concatenate([d, -d]) if len(d) else np.zeros(1)
        steps = rng.choice(d, size=(N_SAMPLES, H)).cumsum(1)
        out[i] = (x[-1] + np.quantile(steps, QUANTILES, axis=0)).T
        out[i, :, 11] = x[-1]
    return tidy_quantiles(out)


# ---------------------------------------------------------------- ARIMA / ETS
def _statsforecast(hist, model, n_jobs=4):
    from statsforecast import StatsForecast
    levels = [int(round(100 * (1 - 2 * q))) for q in QUANTILES[:11]]   # 98, 95, 90, ..., 10
    ids = np.repeat(np.arange(len(hist)), [len(x) for x in hist])
    ds = np.concatenate([np.arange(len(x)) for x in hist])
    df = pd.DataFrame({"unique_id": ids, "ds": ds, "y": np.concatenate(hist)})
    sf = StatsForecast(models=[model], freq=1, n_jobs=n_jobs)
    fc = sf.forecast(df=df, h=H, level=levels).sort_values(["unique_id", "ds"])
    name = repr(model)
    cols = [f"{name}-lo-{l}" for l in levels] + [name] + [f"{name}-hi-{l}" for l in levels[::-1]]
    q = fc[cols].to_numpy().reshape(len(hist), H, len(QUANTILES))
    return tidy_quantiles(np.nan_to_num(q, nan=0.0))


def arima(hist):
    from statsforecast.models import AutoARIMA
    return _statsforecast(hist, AutoARIMA())


def ets(hist):
    from statsforecast.models import AutoETS
    return _statsforecast(hist, AutoETS(model="ZZN"))


# ---------------------------------------------------------------- Rt renewal
# Generation-interval (serial-interval) distributions, gamma in days: (mean, sd).
GENERATION_INTERVAL = {
    "COVID-19": (3.5, 2.4),    # Omicron serial interval, pooled estimate
    "INFLUENZA": (3.6, 1.6),   # seasonal influenza serial interval
    "ILI": (3.6, 1.6),
    "RSV": (7.5, 2.1),         # RSV serial interval
}
COUNT_SOURCES = {"NHSN", "JHU_CSSE"}
R_WINDOW = 3                    # weeks pooled in the R estimate at each step (tuned on 2023-24)
DAMPING = 0.4                   # per-week shrinkage of log R towards 0 (tuned on 2023-24)
MAX_LAG = 4
R_MIN, R_MAX = 0.2, 5.0     # bounds on weekly-scale R, against explosive extrapolation
SIG_MAX = 0.5               # cap on the weekly random-walk sd of log R


def weekly_gi(mean: float, sd: float, max_lag: int = MAX_LAG) -> np.ndarray:
    """Weekly lags 1..max_lag of a daily gamma generation interval, for an infector uniform within its week.
    Lag 0 (same-week transmission) is folded into the weekly-scale R and dropped; weights are renormalised."""
    shape, scale = (mean / sd) ** 2, sd ** 2 / mean
    s = np.linspace(0, 7, 71)[:-1] + 0.05
    w = np.array([np.mean(stats.gamma.cdf(7 * (k + 1) - s, shape, scale=scale)
                          - stats.gamma.cdf(7 * k - s, shape, scale=scale)) for k in range(max_lag + 1)])
    w = w[1:]
    return w / w.sum()


def _lambda(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Total infectiousness Lambda_t = sum_k w_k x_{t-k} for every t (0 before enough history)."""
    lam = np.zeros(len(x))
    for k, wk in enumerate(w, start=1):
        lam[k:] += wk * x[:-k]
    return lam


def renewal(hist: list[np.ndarray], diseases: list[str], sources: list[str], seed: int = 2,
            window: int | None = None, damping: float | None = None) -> np.ndarray:
    """Cori-style R_t from the outbreak's own history, extrapolated as a random walk on log R, propagated
    through the renewal equation, with negative binomial observation noise for counts and gamma noise with
    the same mean-variance form (var = mu^2/k) for rates and percentages."""
    rng = np.random.default_rng(seed)
    window = window or R_WINDOW
    damping = DAMPING if damping is None else damping
    out = np.empty((len(hist), H, len(QUANTILES)))
    eps = 1e-8
    for i, (x, dis, src) in enumerate(zip(hist, diseases, sources)):
        w = weekly_gi(*GENERATION_INTERVAL[dis])
        x = np.clip(x.astype(float), 0, None)
        scale = max(x.max(), eps)
        z = x / scale                               # work on a unit scale; counts rescaled at the end
        lam = _lambda(z, w)
        # R_t over pooled windows of R_WINDOW weeks, where there is history to support it
        t0 = len(w)
        num = np.convolve(z, np.ones(window), "full")[: len(z)]
        den = np.convolve(lam, np.ones(window), "full")[: len(z)]
        valid = np.arange(len(z)) >= t0 + window - 1
        valid &= den > 1e-6
        logr = np.log((num[valid] + 1e-6) / (den[valid] + 1e-6))
        logr = np.clip(logr, np.log(R_MIN), np.log(R_MAX))
        r_now = logr[-1] if len(logr) else 0.0
        sig = np.std(np.diff(logr)) if len(logr) > 2 else 0.3
        sig = float(np.clip(sig, 0.05, SIG_MAX))
        # observation dispersion from one-step renewal residuals mu_t = R_{t-1} Lambda_t
        if len(logr) > 2:
            idx = np.where(valid)[0]
            mu = np.exp(logr[:-1]) * lam[idx[1:]]
            y = z[idx[1:]]
            mu_c = np.maximum(mu * scale, eps)
            y_c = y * scale
            if src in COUNT_SOURCES:
                excess = np.mean((y_c - mu_c) ** 2) - np.mean(mu_c)
                k = np.mean(mu_c ** 2) / excess if excess > 0 else 1e4
            else:
                k = 1 / max(np.mean(((y_c - mu_c) / mu_c) ** 2), 1e-4)
        else:
            k = 10.0
        k = float(np.clip(k, 1.0, 1e4))
        # simulate latent paths
        # log R_{T+h} = damping^h log R_T + random-walk noise (damping 1 = constant R)
        steps = rng.normal(0, sig, size=(N_SAMPLES, H)).cumsum(1)
        logR = np.clip(r_now * damping ** np.arange(1, H + 1) + steps, np.log(R_MIN), np.log(R_MAX))
        path = np.tile(z, (N_SAMPLES, 1))
        for h in range(H):
            lam_next = sum(wk * path[:, -kk] for kk, wk in enumerate(w, start=1) if kk <= path.shape[1])
            path = np.column_stack([path, np.exp(logR[:, h]) * lam_next])
        mu = np.maximum(path[:, len(z):] * scale, eps)
        if src in COUNT_SOURCES:
            p = k / (k + mu)
            obs = rng.negative_binomial(k, p)
        else:
            obs = rng.gamma(k, mu / k)
        out[i] = np.quantile(obs, QUANTILES, axis=0).T
    return tidy_quantiles(out)
