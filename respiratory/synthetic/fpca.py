"""Comparison arm: the repository's FPCA generator with the three fixes suggested by the 2026-11 survey.

1. PCA scores are bootstrapped from real curves (plus a small Gaussian jitter, 10% of each score's sd)
   instead of drawn from a fitted Gaussian.
2. The week-to-week roughness is drawn per curve (log-normal around 0.05) instead of fixed.
3. Values are rounded to the source's reporting precision (integers for counts).

Fitted per (disease, source, geo_level) stratum on the same real outbreaks as the renewal generator's
hold-out fit (seasons 2022-23 and 2023-24); templates (length, total, metadata) are bootstrapped from them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import COUNT_EVENTS, DECIMALS
from .legacy import fpca

FIT_SEASONS = ("2022-23", "2023-24")


def _improved_classes():
    g = fpca()

    class BootShape(g._ShapeModel):
        def fit(self, grids):
            super().fit(grids)
            from sklearn.decomposition import PCA
            k = self.components.shape[0]
            self.scores = (grids - self.mean_curve) @ self.components.T
            self.sd = self.scores.std(0) if k else np.zeros(0)
            return self

        def sample_grid(self):
            z = self.scores[self.rng.integers(len(self.scores))] + self.rng.normal(0, 0.1 * self.sd)
            c = np.clip(self.mean_curve + z @ self.components, 0, None)
            return c / c.sum() if c.sum() > 0 else np.clip(self.mean_curve, 0, None) / np.clip(self.mean_curve, 0, None).sum()

    class Improved(g.SyntheticOutbreakGenerator):
        def _fit_model(self, grids):
            return BootShape(self.n_components, self.rng).fit(np.vstack(grids))

        def sample(self, n, start_uid=1):
            rough = self.roughness
            out = []
            for i in range(n):
                self.roughness = float(np.exp(self.rng.normal(np.log(0.05), 0.5)))
                out.append(super().sample(1, start_uid + i))
            self.roughness = rough
            return pd.concat(out, ignore_index=True)

    return Improved


def generate(real: pd.DataFrame, meta: pd.DataFrame, n_per_stratum: dict, seed: int = 0,
             first_uid: int = 960_001) -> pd.DataFrame:
    """real/meta: real outbreak rows and meta; n_per_stratum: stratum -> number of rows to draw."""
    Improved = _improved_classes()
    m = meta.set_index("unique_id")
    fit = real[real.unique_id.map(m.season).isin(FIT_SEASONS)]
    strata = fit.disease + "|" + fit.unique_id.map(m.source) + "|" + fit.unique_id.map(m.geo_level)
    parts, uid = [], first_uid
    cols = [str(i) for i in range(60)]
    for st, n in n_per_stratum.items():
        f = fit[strata == st]
        if len(f) < 5 or n == 0:
            continue
        gen = Improved(n_components=min(10, len(f) - 1), seed=seed + len(parts)).fit(f)
        s = gen.sample(n, uid)
        src, ev = st.split("|")[1], s.event.iloc[0]
        v = s[cols].to_numpy(float)
        s[cols] = np.round(v, 0 if ev in COUNT_EVENTS else DECIMALS.get(src, 6))
        s["total"] = np.nansum(s[cols].to_numpy(float), 1)
        s["stratum"] = st
        uid += n
        parts.append(s)
    return pd.concat(parts, ignore_index=True)
