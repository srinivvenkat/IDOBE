"""Simulate synthetic surveillance series: a latent renewal epidemic per (pathogen, state), observed through
each real series' fitted observation layer.

One *world* is an independent draw of every latent epidemic. All series of a world that share a pathogen
and a state see the same latent curve (with the stream's lag), HHS-region and national series see the
burden-weighted sum of their states, HSA series see their state's curve times an AR(1) local factor, and
county case and death counts are split from the state count by a Dirichlet-multinomial.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .common import COUNT_EVENTS, DECIMALS, LAG, PATHOGENS, STATE_TO_HHS, gi, pathogen, season_of, state_of
from .fit import PARAMS

BURN_IN = 156        # weeks simulated before the first output week
LOGR_BOUND = 0.8     # |log R| cap per week, against explosive draws
SCALE_JITTER = 0.2   # sd of the log-normal multiplier on each series' amplitude and baseline


@dataclass
class Stress:
    """Out-of-distribution settings for the stress sample (all 1 = in distribution)."""
    dyn_sd: float = 1.0       # multiplies the log R shock sds: sharper, more irregular waves
    noise: float = 1.0        # multiplies a and 1/k: noisier observations
    scale: float = 1.0        # multiplies amplitude and baseline: smaller counts
    phase_sd: float = 0.0     # sd (weeks) of a per-world shift of the seasonal harmonic

    def label(self) -> str:
        return "stress" if (self.dyn_sd, self.noise, self.scale, self.phase_sd) != (1, 1, 1, 0) else "in-dist"


STRESS = Stress(dyn_sd=1.5, noise=2.0, scale=0.5, phase_sd=6.0)


@dataclass
class Params:
    dynamics: dict
    series: pd.DataFrame
    local: dict
    weights: dict = field(default_factory=dict)

    @classmethod
    def load(cls, which: str = "holdout", path=PARAMS) -> "Params":
        """which: 'holdout' (observation layer fitted on 2022-23 and 2023-24) or 'all' (all pre-test weeks)."""
        loc = json.loads((path / "local.json").read_text())
        return cls(json.loads((path / "dynamics.json").read_text()),
                   pd.read_csv(path / f"series_{which}.csv", dtype={"location_fips": str, "target": str}),
                   loc, loc.pop("weights"))


class World:
    def __init__(self, params: Params, dates: pd.DatetimeIndex, seed: int, mode: str = "holdout",
                 stress: Stress | None = None, pathogens=PATHOGENS):
        """mode 'holdout': dynamics pooled over the last two training seasons for every week.
        mode 'by_season': each week uses the dynamics fitted to its own season (pooled fit if none)."""
        self.p, self.dates, self.mode = params, dates, mode
        self.stress = stress or Stress()
        self.rng = np.random.default_rng(seed)
        states = sorted({state_of("state", f) for f in params.series.query("geo_level == 'state'").location_fips}
                        | set(params.weights))
        self.states = [s for s in states if s]
        self.latent = {p: self._simulate(p) for p in pathogens}
        self._local: dict = {}

    # ---------------------------------------------------------------- latent epidemics
    def _coefs(self, p: str, all_dates: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        d = self.p.dynamics[p]
        if self.mode == "holdout":
            f = d["holdout"]
            return (np.tile(f["coef"], (len(all_dates), 1)), np.full(len(all_dates), f["sd_common"]),
                    np.full(len(all_dates), f["sd_state"]))
        fits = [d["by_season"].get(season_of(t), d["pooled"]) for t in all_dates]
        return (np.array([f["coef"] for f in fits]), np.array([f["sd_common"] for f in fits]),
                np.array([f["sd_state"] for f in fits]))

    def _simulate(self, p: str) -> pd.DataFrame:
        rng, st = self.rng, self.stress
        all_dates = pd.date_range(end=self.dates[-1], periods=len(self.dates) + BURN_IN, freq="7D")
        coef, sdc, sds = self._coefs(p, all_dates)
        cal = self.p.dynamics[p].get("calibration", {})
        coef = coef.copy()
        coef[:, 3] *= cal.get("beta_scale", 1.0)
        g = cal.get("sd_scale", 1.0) * st.dyn_sd
        sdc, sds = sdc * g, sds * g
        woy = all_dates.isocalendar().week.to_numpy(float) + rng.normal(0, st.phase_sd)
        ang = 2 * np.pi * woy / 52.18
        w = gi(p)
        S, T, L = len(self.states), len(all_dates), len(w)
        z = np.ones((S, T))
        lr = np.zeros((S, T))
        z[:, :L] = np.exp(rng.normal(0, 0.5, size=(S, 1)))
        for t in range(L, T):
            lam = sum(w[k - 1] * z[:, t - k] for k in range(1, L + 1))
            c = coef[t]
            mu = (c[0] + c[1] * np.cos(ang[t]) + c[2] * np.sin(ang[t]) + c[3] * np.log(z[:, t - 1])
                  + c[4] * lr[:, t - 1] + c[5] * lr[:, t - 2])
            lr[:, t] = np.clip(mu + rng.normal(0, sdc[t]) + rng.normal(0, sds[t], size=S), -LOGR_BOUND, LOGR_BOUND)
            z[:, t] = np.clip(np.exp(lr[:, t]) * lam, 1e-6, 1e6)
        return pd.DataFrame(z[:, BURN_IN - 8:].T, index=all_dates[BURN_IN - 8:], columns=self.states)

    def latent_for(self, p: str, geo_level: str, fips: str, key: str) -> np.ndarray:
        """Latent curve over self.dates (plus 8 lead weeks for lags) for one series' geography."""
        z = self.latent[p]
        wts = pd.Series(self.p.weights).reindex(z.columns).fillna(1e-4)
        if geo_level == "national":
            return (z * wts).sum(1).to_numpy() / wts.sum()
        if geo_level == "hhs_region":
            cols = [s for s in z.columns if STATE_TO_HHS.get(s) == fips]
            return (z[cols] * wts[cols]).sum(1).to_numpy() / wts[cols].sum()
        s = state_of(geo_level, fips)
        base = z[s].to_numpy() if s in z else z.mean(1).to_numpy()
        if geo_level == "hsa":
            return base * np.exp(self._ar1(self.p.local[key], len(base)))
        return base

    def _ar1(self, par: dict, n: int) -> np.ndarray:
        rho, sd = par["rho"], par["sd"] * self.stress.dyn_sd
        u = np.empty(n)
        u[0] = self.rng.normal(0, sd / np.sqrt(1 - rho ** 2))
        e = self.rng.normal(0, sd, n)
        for t in range(1, n):
            u[t] = rho * u[t - 1] + e[t]
        return u

    # ---------------------------------------------------------------- observation
    def expected(self, r) -> np.ndarray:
        """Expected value of one series over self.dates, lagged by the stream's delay.

        The latent curve is mapped by a power law y = y05 (z / z05)^alpha whose 5th and 95th percentiles
        are the real series' trend percentiles b and b + c, so the synthetic series has the real series'
        trough level and trough-to-peak range, whatever the latent amplitude."""
        p = pathogen(r.disease)
        key = f"{r.source}|{r.disease}|{r.event}"
        z = self.latent_for(p, r.geo_level, r.location_fips, key)
        lag = LAG.get(f"{r.source}|{r.event}", 0)
        z = z[8 - lag: len(z) - lag]
        j = np.exp(self.rng.normal(0, SCALE_JITTER, 2)) * self.stress.scale
        lo = max(r.b, 0.02 * (r.b + r.c), 1e-6) * j[0]
        hi = max((r.b + r.c) * j[1], 2 * lo)
        z05, z95 = np.quantile(z, [0.05, 0.95])
        alpha = np.log(hi / lo) / max(np.log(z95 / z05), 1e-3)
        return lo * (z / z05) ** min(alpha, 4.0)

    def observe(self, r, mu: np.ndarray) -> np.ndarray:
        rng, nm = self.rng, self.stress.noise
        ik = r.inv_k * nm
        mu = np.maximum(mu, 1e-9)
        if r.event in COUNT_EVENTS:
            return self._nb(mu, ik).astype(float)
        a = r.a * nm
        if a > 0:
            y = a * self._nb(mu / a, ik)
        elif ik > 0:
            y = rng.gamma(1 / ik, mu * ik)
        else:
            y = mu
        return np.round(y, DECIMALS.get(r.source, 6))

    def _nb(self, mu: np.ndarray, ik: float) -> np.ndarray:
        if ik <= 1e-6:
            return self.rng.poisson(mu)
        k = 1 / ik
        return self.rng.negative_binomial(k, k / (k + mu))

    def counties(self, rows: pd.DataFrame, state_count: np.ndarray, key: str) -> np.ndarray:
        """Dirichlet-multinomial split of a state's weekly count over its counties (rows: county params)."""
        par = self.p.local[key]
        pi = np.maximum(rows.c.to_numpy(), 1e-3)
        pi = pi / pi.sum()
        u = np.column_stack([self._ar1(par, len(state_count)) for _ in range(len(rows))])
        share = pi * np.exp(u)
        share /= share.sum(1, keepdims=True)
        out = np.zeros((len(state_count), len(rows)))
        for t, n in enumerate(state_count.astype(int)):
            if n > 0:
                out[t] = self.rng.multinomial(n, self.rng.dirichlet(par["kappa"] * share[t] + 1e-6))
        return out


def simulate_series(params: Params, templates: pd.DataFrame, dates: pd.DatetimeIndex, seed: int, world_id: str,
                    mode: str = "holdout", stress: Stress | None = None, pathogens=PATHOGENS) -> pd.DataFrame:
    """Long-format synthetic series (series_long schema plus `world`) for the given template series."""
    w = World(params, dates, seed, mode, stress, pathogens)
    out = []

    def emit(r, y):
        out.append(pd.DataFrame({
            "series_id": f"{world_id}|{r.series_id}", "source": r.source, "disease": r.disease,
            "location": r.location, "location_fips": r.location_fips, "geo_level": r.geo_level, "event": r.event,
            "target": r.target, "date": dates, "value": y, "world": world_id, "template": r.series_id}))

    state_counts = {}
    for r in templates[templates.geo_level != "county"].itertuples(index=False):
        y = w.observe(r, w.expected(r))
        emit(r, y)
        if r.source == "JHU_CSSE" and r.geo_level == "state":
            state_counts[(r.event, state_of("state", r.location_fips))] = y
    cty = templates[templates.geo_level == "county"]
    if len(cty):
        cty = cty.assign(state=[state_of("county", f) for f in cty.location_fips])
        for (ev, s), g in cty.groupby(["event", "state"]):
            n = state_counts.get((ev, s))
            if n is None:
                continue
            counts = w.counties(g, n, f"JHU_CSSE|COVID-19|{ev}")
            for j, r in enumerate(g.itertuples(index=False)):
                emit(r, counts[:, j])
    return pd.concat(out, ignore_index=True)
