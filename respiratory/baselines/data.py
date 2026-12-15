"""Load respiratory IDOBE outbreaks as arrays, mark interpolated weeks, and build the benchmark splits.

Splits (see writeup/main_TR.tex, "Benchmark splits"):

* ``temporal``: test = outbreaks peaking in 2024-25 or 2025-26, validation = 2023-24, training = earlier
  seasons. A whole season goes to one side, so every spatial level of a test outbreak is held out with it.
  2026-27 (partial) is never used.
* ``random``: the v1-style random split, for the leakage comparison. The scored outbreaks are the same as in
  ``temporal``; training and validation are a random 80/20 draw, of the same total size as temporal
  training + validation, from all other outbreaks, so they include other levels, sources and locations of
  the test seasons.
* ``xpath-<P>``: cross-pathogen. Train on pre-test seasons of the other pathogens only, test on pathogen P.
  ILI counts as influenza here, so it is dropped from training when P is influenza.

The scored set is a fixed stratified sample of the temporal test set: at most ``PER_STRATUM`` outbreaks per
(disease, source, geo_level) stratum, drawn with a fixed seed.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
TEST_SEASONS = ("2024-25", "2025-26")
VAL_SEASON = "2023-24"
EXCLUDED_SEASONS = ("2026-27",)
PER_STRATUM = 60
SEED = 20261215
H = 4                 # forecast horizons 1..H
MIN_ORIGIN = 7        # first origin index u: 8 observed weeks
PATHOGENS = ("COVID-19", "INFLUENZA", "RSV")


@dataclass
class Outbreak:
    uid: int
    values: np.ndarray        # row values, padding included
    dates: pd.DatetimeIndex   # week-ending dates of the values
    imputed: np.ndarray       # True where the value was interpolated (never scored)
    disease: str
    source: str
    geo_level: str
    location_fips: str
    series_id: str
    season: str

    @property
    def stratum(self) -> str:
        return f"{self.disease}|{self.source}|{self.geo_level}"

    def origins(self, h: int = H) -> range:
        """Forecast origins u with MIN_ORIGIN <= u <= len - 1 - h (all h horizons inside the row)."""
        return range(MIN_ORIGIN, len(self.values) - h)


def load_meta() -> pd.DataFrame:
    meta = pd.read_csv(DATA / "outbreaks_respiratory_meta.csv", dtype={"location_fips": str, "target": str})
    wide = pd.read_csv(DATA / "outbreaks_respiratory.csv", usecols=["unique_id", "disease", "event", "start_date", "duration"])
    m = meta.merge(wide, on="unique_id")
    m["stratum"] = m.disease + "|" + m.source + "|" + m.geo_level
    return m


def load_outbreaks(uids=None) -> dict[int, Outbreak]:
    """Outbreak rows as arrays, with the weeks that were interpolated (missing in series_long) flagged."""
    meta = load_meta()
    if uids is not None:
        meta = meta[meta.unique_id.isin(set(uids))]
    wide = pd.read_csv(DATA / "outbreaks_respiratory.csv")
    wide = wide[wide.unique_id.isin(set(meta.unique_id))].set_index("unique_id")
    cols = [str(i) for i in range(60)]
    series = pd.read_csv(DATA / "series_long.csv.gz", usecols=["series_id", "date", "value"], parse_dates=["date"])
    series = series[series.series_id.isin(set(meta.series_id))]
    observed = {sid: g.set_index("date")["value"] for sid, g in series.groupby("series_id")}
    out = {}
    for r in meta.itertuples(index=False):
        row = wide.loc[r.unique_id, cols].to_numpy(dtype=float)
        vals = row[~np.isnan(row)]
        dates = pd.date_range(pd.Timestamp(wide.loc[r.unique_id, "start_date"]), periods=len(vals), freq="7D")
        obs = observed[r.series_id].reindex(dates)
        out[r.unique_id] = Outbreak(r.unique_id, vals, dates, obs.isna().to_numpy(), r.disease, r.source,
                                    r.geo_level, str(r.location_fips), r.series_id, r.season)
    return out


def scored_sample(meta: pd.DataFrame, per_stratum: int = PER_STRATUM, seed: int = SEED) -> pd.DataFrame:
    test = meta[meta.season.isin(TEST_SEASONS)]
    rng = np.random.default_rng(seed)
    parts = []
    for _, g in test.sort_values("unique_id").groupby("stratum"):
        idx = rng.choice(len(g), size=min(per_stratum, len(g)), replace=False)
        parts.append(g.iloc[np.sort(idx)])
    return pd.concat(parts)


def pathogen(disease: str) -> str:
    return "INFLUENZA" if disease == "ILI" else disease


def split(meta: pd.DataFrame, name: str, scored: pd.DataFrame, seed: int = SEED):
    """Return (train_uids, val_uids, test_uids) for a split."""
    usable = meta[~meta.season.isin(EXCLUDED_SEASONS)]
    pre = usable[~usable.season.isin(TEST_SEASONS)]
    t_train = pre[pre.season != VAL_SEASON]
    t_val = pre[pre.season == VAL_SEASON]
    test = scored.unique_id.to_numpy()
    if name == "temporal":
        return t_train.unique_id.to_numpy(), t_val.unique_id.to_numpy(), test
    if name == "random":
        pool = usable[~usable.unique_id.isin(set(test))].unique_id.to_numpy()
        rng = np.random.default_rng(seed)
        draw = rng.choice(pool, size=len(t_train) + len(t_val), replace=False)
        n_tr = int(round(0.8 * len(draw)))
        return np.sort(draw[:n_tr]), np.sort(draw[n_tr:]), test
    if name.startswith("xpath-"):
        target = name.split("-", 1)[1]
        keep = lambda d: d.disease.map(pathogen) != target
        tr, va = t_train[keep(t_train)], t_val[keep(t_val)]
        te = scored[scored.disease.map(pathogen) == target]
        return tr.unique_id.to_numpy(), va.unique_id.to_numpy(), te.unique_id.to_numpy()
    raise ValueError(name)
