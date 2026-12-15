"""Full-season (outbreak-agnostic) track: forecast the whole 2024-25 and 2025-26 seasons of every series in
the scored sample, at every week, without knowing where outbreaks begin or end.

    python -m respiratory.baselines.run_fullseason [--models persistence ets renewal Chronos2 NHITS ...]

Origins are every week from 2024-07-06 to 2026-06-27 minus H weeks with at least 8 observed weeks of
history; the history is the series' last HIST weeks (capped for the local fits). Targets that are missing
in the series are not scored. Neural models are refitted with their tuned hyperparameters on the temporal
training outbreaks (seed 1) and applied to the series windows.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from . import local_models as lm
from .common import OUT
from .data import DATA, H, load_meta, scored_sample
from .scoring import NWIS_EPS, bias, coverage, to_hubverse, wis

START, END = pd.Timestamp("2024-07-06"), pd.Timestamp("2026-06-27")
HIST = 52
MIN_HIST = 8


def build(meta):
    scored = scored_sample(meta)
    sids = scored.drop_duplicates("series_id")
    s = pd.read_csv(DATA / "series_long.csv.gz", usecols=["series_id", "date", "value"], parse_dates=["date"])
    s = s[s.series_id.isin(set(sids.series_id))]
    rows, hist, ys = [], [], []
    for sid, g in s.groupby("series_id"):
        x = g.set_index("date")["value"].sort_index()
        x = x.reindex(pd.date_range(x.index.min(), x.index.max(), freq="7D"))
        filled = x.interpolate(limit=2, limit_area="inside")
        for t in x.index[(x.index >= START) & (x.index <= END - pd.Timedelta(weeks=H))]:
            past = filled[:t].iloc[-HIST:]
            past = past[past.notna().cumsum() > 0]
            if past.isna().any():
                past = past[past.index > past[past.isna()].index.max()]
            if len(past) < MIN_HIST:
                continue
            fut = x.reindex(pd.date_range(t + pd.Timedelta(weeks=1), periods=H, freq="7D"))
            rows.append((sid, t))
            hist.append(past.to_numpy(float))
            ys.append(fut.to_numpy(float))
    tasks = pd.DataFrame(rows, columns=["series_id", "reference_date"])
    info = sids.set_index("series_id").loc[tasks.series_id]
    tasks["stratum"] = info.stratum.to_numpy()
    tasks["disease"] = info.disease.to_numpy()
    tasks["source"] = info.source.to_numpy()
    return tasks, hist, np.array(ys)


def score(model, tasks, q, y, peak):
    n = len(tasks)
    df = pd.DataFrame({
        "model": model, "series_id": np.repeat(tasks.series_id, H), "stratum": np.repeat(tasks.stratum, H),
        "reference_date": np.repeat(tasks.reference_date, H), "horizon": np.tile(np.arange(1, H + 1), n),
        "y": y.ravel(), "wis": wis(q, np.nan_to_num(y)).ravel(), "ae": np.abs(q[:, :, 11] - np.nan_to_num(y)).ravel(),
        "cov50": coverage(q, y, 0.5).ravel(), "cov95": coverage(q, y, 0.95).ravel(), "bias": bias(q, np.nan_to_num(y)).ravel(),
    })
    df["nwis"] = (df.wis + NWIS_EPS) / (df.y + NWIS_EPS)
    df["nwis_ok"] = df.y >= 0.1 * df.series_id.map(peak)
    df["unique_id"] = df.series_id
    df["origin"] = (df.reference_date - START).dt.days // 7
    return df[np.isfinite(df.y)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["persistence", "ets", "renewal", "Chronos2"])
    a = ap.parse_args(argv)
    meta = load_meta()
    tasks, hist, y = build(meta)
    peak = pd.Series(np.nanmax(y, axis=1)).groupby(tasks.series_id.to_numpy()).max()
    print(f"full season: {tasks.series_id.nunique()} series, {len(tasks)} origins", flush=True)
    (OUT / "scores").mkdir(parents=True, exist_ok=True)
    (OUT / "model-output").mkdir(parents=True, exist_ok=True)
    for m in a.models:
        t = time.time()
        if m == "persistence":
            q = lm.persistence(hist)
        elif m == "ets":
            q = lm.ets(hist)
        elif m == "arima":
            q = lm.arima(hist)
        elif m == "renewal":
            q = lm.renewal(hist, list(tasks.disease), list(tasks.source))
        elif m == "Chronos2":
            from .run_chronos import forecast
            q = forecast(hist)
        else:
            from . import global_models as gm
            from .data import load_outbreaks, split
            from .run_global import best_params
            tr, _, _ = split(meta, "temporal", scored_sample(meta))
            obs = load_outbreaks(tr)
            nf = gm.fit(m, best_params(m), {str(u): obs[u].values for u in tr}, seed=1)
            q = gm.predict(nf, hist)
        score(m, tasks, q, y, peak).to_parquet(OUT / "scores" / f"{m}__fullseason.parquet", index=False)
        (OUT / "model-output" / m).mkdir(exist_ok=True)
        n = len(tasks)
        to_hubverse(m, np.repeat(tasks.series_id.to_numpy(), H), np.repeat(tasks.reference_date.to_numpy(), H),
                    np.tile(np.arange(1, H + 1), n), q.reshape(n * H, -1)).to_parquet(
            OUT / "model-output" / m / "fullseason.parquet", index=False)
        print(f"{m}: {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
