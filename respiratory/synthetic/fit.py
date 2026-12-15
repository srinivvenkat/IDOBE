"""Fit the renewal generator's parameters on real series, using only weeks before the hold-out seasons.

    python -m respiratory.synthetic.fit            # -> output/params/{dynamics.json, series.csv, local.json}

Three parts, all fitted on weeks before 2024-07-01 (the start of the 2024-25 hold-out season). The hold-out sample uses
parameters fitted on the last two training seasons (2022-23 and 2023-24); the augmentation sample uses all
pre-test weeks:

1. Latent dynamics, per pathogen (``fit_dynamics``). Every state-level series (all sources but ILINet,
   whose state series mix influenza with other causes of ILI) is smoothed, an empirical
   weekly R_t is computed with the renewal equation (Lambda_t from the pathogen's weekly generation
   interval, as in the renewal baseline), and log R_t is regressed on a yearly harmonic, the previous week's
   log incidence (density dependence, which ends waves) and the two previous weeks' log R_t (momentum):

       log R_t = c0 + c1 cos(2 pi woy/52) + c2 sin(2 pi woy/52) + beta l_{t-1} + phi1 log R_{t-1}
                 + phi2 log R_{t-2} + e_t

   l is log smoothed incidence minus the series mean. Series whose residual sd is more than 3 times the
   median series' (e.g. NHSN influenza in American Samoa) are dropped and the regression refitted. The
   residual e_t is split into a part common to all states in a week (national shock) and a state part. One fit pools the last two training seasons (used for
   the hold-out sample); one fit per training season (used for the augmentation sample).

2. Observation layer, per real series (``fit_observation``). Trend m_t = smoothed series; baseline b = 5th
   percentile of m and amplitude c = 95th percentile of m minus b; noise variance a m + m^2 / k from the
   residuals (a = 1 for counts, so counts are negative binomial; for percentages and rates a is the inverse
   effective denominator, so the value is a scaled negative binomial count, rounded to the source's
   reporting precision).

3. Sub-state allocation (``fit_local``). HSA (NSSP) and county (JHU CSSE) series follow their state's
   latent curve times exp(u_t), u an AR(1) fitted to the log ratio of the scale-free child and state trends.
   County counts are split from the state count with a Dirichlet-multinomial whose concentration kappa is
   fitted by moments.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .common import (COUNT_EVENTS, OUT, PATHOGENS, TEST_START, gi, pathogen, smooth, state_of)

PARAMS = OUT / "params"
RESID_FACTOR = 0.656         # var(y - smooth(y)) / var(noise) for white noise and the sigma = 1.5 kernel
HOLDOUT_FIT_SEASONS = (2022, 2023)   # season start years pooled for the hold-out dynamics (2022-23, 2023-24)
HOLDOUT_FIT_START = pd.Timestamp("2022-07-01")   # observation layer of the hold-out sample: same two seasons
MIN_WEEKS = 26
FLOOR = 0.02                  # floor added before logs, as a fraction of the series' 99th percentile


def _filled(values: np.ndarray) -> np.ndarray:
    return pd.Series(values).interpolate(limit_direction="both").to_numpy()


def _season_year(dates: pd.Series) -> np.ndarray:
    return np.where(dates.dt.month >= 7, dates.dt.year, dates.dt.year - 1)


# ------------------------------------------------------------------------------------------------ dynamics
def dynamics_rows(series: pd.DataFrame) -> pd.DataFrame:
    """Empirical log R_t and lagged log incidence for every state-level series (pre-test weeks)."""
    st = series[(series.geo_level == "state") & (series.date < TEST_START) & (series.source != "ILINET")]
    out = []
    for sid, g in st.groupby("series_id", sort=False):
        y = g.value.to_numpy(float)
        if np.isnan(y).mean() > 0.2 or len(y) < 60:
            continue
        p = pathogen(g.disease.iloc[0])
        w = gi(p)
        y = _filled(y)
        z = smooth(y) + FLOOR * np.quantile(y, 0.99) + 1e-9
        lam = np.zeros(len(z))
        for k, wk in enumerate(w, 1):
            lam[k:] += wk * z[:-k]
        L = len(w)
        logr = np.log(z[L:] / lam[L:])
        ell = np.log(z) - np.log(z).mean()
        out.append(pd.DataFrame({
            "series_id": sid, "pathogen": p, "state": state_of("state", g.location_fips.iloc[0]),
            "date": g.date.iloc[L:].to_numpy(), "logR": logr, "l_prev": ell[L - 1:-1],
            "logR_prev": np.r_[np.nan, logr[:-1]], "logR_prev2": np.r_[np.nan, np.nan, logr[:-2]]}))
    d = pd.concat(out).dropna()
    d["season_year"] = _season_year(d.date)
    d["woy"] = d.date.dt.isocalendar().week.astype(float).to_numpy()
    return d


def _ols(d: pd.DataFrame) -> dict:
    def ls(d):
        ang = 2 * np.pi * d.woy.to_numpy() / 52.18
        X = np.column_stack([np.ones(len(d)), np.cos(ang), np.sin(ang), d.l_prev, d.logR_prev, d.logR_prev2])
        coef, *_ = np.linalg.lstsq(X, d.logR.to_numpy(), rcond=None)
        return coef, d.logR.to_numpy() - X @ coef
    coef, res = ls(d)
    sd = pd.Series(res).groupby(d.series_id.to_numpy()).std()
    keep = sd.index[sd <= 3 * sd.median()]
    dropped = sorted(set(sd.index) - set(keep))
    d = d[d.series_id.isin(keep)]
    coef, res = ls(d)
    common = pd.Series(res).groupby(d.date.to_numpy()).transform("mean").to_numpy()
    return {"coef": coef.round(5).tolist(), "sd_common": float(np.std(common)),
            "sd_state": float(np.std(res - common)), "n": int(len(d)), "dropped_series": dropped}


def fit_dynamics(rows: pd.DataFrame) -> dict:
    out = {}
    for p in PATHOGENS:
        d = rows[rows.pathogen == p]
        per = {}
        for sy, g in d.groupby("season_year"):
            if len(g) >= 500:
                per[f"{sy}-{str(sy + 1)[2:]}"] = _ols(g)
        out[p] = {"holdout": _ols(d[d.season_year.isin(HOLDOUT_FIT_SEASONS)]), "by_season": per,
                  "pooled": _ols(d)}
    return out


# ------------------------------------------------------------------------------------------------ observation
def _noise(y: np.ndarray, m: np.ndarray, count: bool) -> tuple[float, float]:
    """(a, 1/k) in var = a m + m^2 / k, by iteratively reweighted least squares on squared residuals."""
    r2 = (y - m) ** 2 / RESID_FACTOR
    ok = m > 0
    m, r2 = m[ok], r2[ok]
    if len(m) < 10:
        return (1.0 if count else 0.0), 0.05
    a, ik = (1.0 if count else float(np.median(r2 / m))), 0.05
    for _ in range(4):
        v = np.maximum(a * m + ik * m ** 2, 1e-12)
        w = 1 / v
        if count:
            ik = max(np.sum(w * m ** 2 * (r2 - m)) / np.sum(w * m ** 4), 0.0)
        else:
            X = np.column_stack([m, m ** 2]) * np.sqrt(w)[:, None]
            from scipy.optimize import nnls
            (a, ik), _ = nnls(X, r2 * np.sqrt(w))
    return float(a), float(min(ik, 5.0))


def fit_observation(series: pd.DataFrame, start: pd.Timestamp | None = None) -> pd.DataFrame:
    """Per-series observation parameters from the weeks in [start, TEST_START)."""
    rows = []
    pre = series[(series.date < TEST_START) & (series.date >= (start or pd.Timestamp.min))]
    for sid, g in pre.groupby("series_id", sort=False):
        y = g.value.to_numpy(float)
        if (~np.isnan(y)).sum() < MIN_WEEKS:
            continue
        f = g.iloc[0]
        count = f.event in COUNT_EVENTS
        yf = _filled(y)
        m = smooth(yf)
        obs = ~np.isnan(y)
        a, ik = _noise(yf[obs], m[obs], count)
        b = float(np.quantile(m, 0.05))
        rows.append({"series_id": sid, "source": f.source, "disease": f.disease, "event": f.event,
                     "geo_level": f.geo_level, "location": f.location, "location_fips": f.location_fips,
                     "target": f.target, "b": b, "c": float(np.quantile(m, 0.95) - b), "a": a, "inv_k": ik,
                     "n_fit": int(obs.sum())})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ sub-state
def _ar1(u: list[np.ndarray]) -> tuple[float, float]:
    x = np.concatenate([v[:-1] for v in u])
    y = np.concatenate([v[1:] for v in u])
    rho = float(np.clip(np.dot(x, y) / np.dot(x, x), 0, 0.99))
    sd = float(np.std(y - rho * x))
    return rho, sd


def fit_local(series: pd.DataFrame) -> dict:
    """AR(1) of the log ratio between each child (HSA or county) trend and its state's trend."""
    pre = series[series.date < TEST_START]
    out = {}
    for source, level in (("NSSP", "hsa"), ("JHU_CSSE", "county")):
        for (dis, ev), g in pre[pre.source == source].groupby(["disease", "event"]):
            states = {}
            for sid, s in g[g.geo_level == "state"].groupby("series_id"):
                y = _filled(s.value.to_numpy(float))
                m = smooth(y)
                states[state_of("state", s.location_fips.iloc[0])] = pd.Series(m / max(np.quantile(m, .95), 1e-9),
                                                                              index=s.date.to_numpy())
            us = []
            for sid, s in g[g.geo_level == level].groupby("series_id"):
                st = states.get(state_of(level, s.location_fips.iloc[0]))
                y = s.value.to_numpy(float)
                if st is None or np.isnan(y).mean() > 0.2:
                    continue
                m = smooth(_filled(y))
                q = np.quantile(m, 0.95)
                if q <= 0:
                    continue
                par = st.reindex(s.date.to_numpy()).to_numpy()
                ok = ~np.isnan(par)
                u = np.log(m[ok] / q + FLOOR) - np.log(par[ok] + FLOOR)
                if len(u) > 20:
                    us.append(u - u.mean())
            if not us:
                continue
            rho, sd = _ar1(us)
            rec = {"rho": rho, "sd": sd, "n_series": len(us)}
            if level == "county":
                rec["kappa"] = _dm_kappa(g)
            out[f"{source}|{dis}|{ev}"] = rec
    return out


def _dm_kappa(g: pd.DataFrame) -> float:
    """Dirichlet-multinomial concentration of county counts around their smoothed shares of the state count."""
    g = g.assign(state=[state_of(l, f) for l, f in zip(g.geo_level, g.location_fips)])
    cty = g[g.geo_level == "county"].pivot_table(index="date", columns="series_id", values="value", aggfunc="first")
    st_of = g[g.geo_level == "county"].drop_duplicates("series_id").set_index("series_id").state
    R, N = [], []
    for st, cols in st_of.groupby(st_of).groups.items():
        n = cty[list(cols)].fillna(0).clip(lower=0).to_numpy()
        tot = n.sum(1)
        keep = tot >= 50
        if keep.sum() < 20 or n.shape[1] < 3:
            continue
        sm = np.column_stack([smooth(n[:, j]) for j in range(n.shape[1])]) + 1e-9
        p = sm / sm.sum(1, keepdims=True)
        n, p, tot = n[keep], p[keep], tot[keep]
        e = tot[:, None] * p
        R.append(((n - e) ** 2).sum(1) / (e * (1 - p)).sum(1) / RESID_FACTOR)
        N.append(tot)
    R, N = np.concatenate(R), np.concatenate(N)
    grid = np.logspace(0, 6, 121)
    loss = [np.mean((np.log(R) - np.log((N + k) / (1 + k))) ** 2) for k in grid]
    return float(grid[int(np.argmin(loss))])


def burden_weights(series: pd.DataFrame) -> dict:
    """Relative state weights for national and HHS aggregates: share of JHU CSSE cumulative cases."""
    j = series[(series.source == "JHU_CSSE") & (series.event == "CASES") & (series.geo_level == "state")]
    tot = j.groupby("location_fips").value.sum()
    return {state_of("state", k): float(v / tot.sum()) for k, v in tot.items()}


def main() -> None:
    from .common import load_series
    series = load_series()
    PARAMS.mkdir(parents=True, exist_ok=True)
    rows = dynamics_rows(series)
    dyn = fit_dynamics(rows)
    (PARAMS / "dynamics.json").write_text(json.dumps(dyn, indent=1))
    for p, d in dyn.items():
        print(p, "hold-out fit", d["holdout"])
    obs = fit_observation(series)
    obs.to_csv(PARAMS / "series_all.csv", index=False)
    obs = fit_observation(series, HOLDOUT_FIT_START)
    obs.to_csv(PARAMS / "series_holdout.csv", index=False)
    print(obs.groupby(["source", "geo_level"])[["a", "inv_k"]].median())
    loc = fit_local(series)
    loc["weights"] = burden_weights(series)
    (PARAMS / "local.json").write_text(json.dumps(loc, indent=1))
    print({k: v for k, v in loc.items() if k != "weights"})


if __name__ == "__main__":
    main()
