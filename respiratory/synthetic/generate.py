"""Generate synthetic outbreak samples with the renewal generator, segmented like the real data.

    python -m respiratory.synthetic.fit                         # once: fit parameters on pre-2024-25 weeks
    python -m respiratory.synthetic.generate holdout            # in-distribution hold-out sample
    python -m respiratory.synthetic.generate stress             # out-of-distribution hold-out sample
    python -m respiratory.synthetic.generate augment            # training-era augmentation sample

Each sample is a set of independent synthetic *worlds*. A world simulates every template series (a real
series with fitted observation parameters) for the sample's calendar, the full series are segmented with the
same prominence segmenter as the real data (`respiratory.segment.prominence`, COVID-19 preset for COVID-19),
and each segment becomes a row with 4 weeks of context padding, exactly as in `build_outbreaks`.

* holdout: worlds run 2022-07 to 2026-06 with dynamics and observation layer fitted on 2022-23 and 2023-24;
  outbreaks peaking in 2024-25 or 2025-26 are kept. Templates are the series that still report in the
  hold-out seasons. The scored sample draws, per (disease, source, geo_level) stratum, as many outbreaks as
  the real scored hold-out set has (`respiratory.baselines.data.scored_sample`).
* stress: as holdout, with sharper and more irregular waves, noisier observations, half the counts and a
  shifted seasonal phase (`world.STRESS`). Its own seeds.
* augment: worlds over each template's own pre-test coverage (up to 2024-06), dynamics fitted per season,
  observation layer fitted on all pre-test weeks, all series including JHU CSSE counties. Its own seeds.

Outputs in respiratory/synthetic/output/<sample>/: outbreaks.csv (columns of outbreaks_respiratory.csv,
unique_id from 900001 / 920001 / 940001), outbreaks_meta.csv (provenance, world, template, season, holdout
flags), scored.csv (the stratified scored sample, hold-out samples only).
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from ..segment import COUNT_EVENTS, contiguous_runs, prominence
from .common import OUT, TEST_START, pathogen, season_of
from .world import STRESS, Params, simulate_series

PAD, N_COLS = 4, 60
SAMPLES = {
    # name: (params, mode, stress, first seed, first unique_id, worlds)
    "holdout": ("holdout", "holdout", None, 10_000, 900_001, 12),
    "stress": ("holdout", "holdout", STRESS, 20_000, 920_001, 12),
    "augment": ("all", "by_season", None, 30_000, 940_001, 3),
}
HOLDOUT_CAL = pd.date_range("2022-07-02", "2026-06-27", freq="7D")
HOLDOUT_SEASONS = ("2024-25", "2025-26")
HSA_PER_WORLD = 60    # HSA templates drawn per pathogen and world in the hold-out samples (675 exist)


def segment_rows(syn: pd.DataFrame, first_uid: int, seasons=None):
    """Segment every synthetic series and cut padded outbreak rows (build_outbreaks conventions)."""
    rows, meta = [], []
    for sid, g in syn.groupby("series_id", sort=False):
        vals = g.value.to_numpy(float)
        dates = pd.DatetimeIndex(g.date)
        f = g.iloc[0]
        for lo_run, hi_run in contiguous_runs(vals):
            v = vals[lo_run:hi_run + 1]
            for k, s in enumerate(prominence(v, f.event in COUNT_EVENTS, covid=f.disease == "COVID-19")):
                a, b = lo_run + s.start, lo_run + s.end
                peak = dates[lo_run + s.peak]
                if seasons and season_of(peak) not in seasons:
                    continue
                lo, hi = max(a - PAD, lo_run), min(b + PAD, hi_run)
                x = vals[lo:hi + 1]
                uid = first_uid + len(rows)
                rows.append([uid, f.disease, f.location, f.event, dates[lo].date(), dates[hi].date(), b - a,
                             round(float(x.sum()), 6)] + x.round(6).tolist() + [np.nan] * (N_COLS - len(x)))
                meta.append({"unique_id": uid, "series_id": sid, "segment_id": f"{sid}#{k:02d}",
                             "source": f.source, "geo_level": f.geo_level, "location_fips": f.location_fips,
                             "target": f.target, "core_start_date": dates[a].date(), "core_end_date": dates[b].date(),
                             "peak_date": peak.date(), "season": season_of(peak),
                             "holdout": season_of(peak) in HOLDOUT_SEASONS,
                             "truncated": bool(a - lo < PAD or hi - b < PAD), "n_interpolated": 0,
                             "method": "prominence", "world": f.world, "template": f.template})
    cols = ["unique_id", "disease", "location", "event", "start_date", "end_date", "duration", "total"]
    return pd.DataFrame(rows, columns=cols + [str(i) for i in range(N_COLS)]), pd.DataFrame(meta)


def holdout_templates(params: Params, rng: np.random.Generator) -> pd.DataFrame:
    """Series that still report in the hold-out seasons; a random subset of HSAs per pathogen."""
    idx = pd.read_csv(OUT.parent.parent / "data" / "series_index.csv", usecols=["series_id", "last_date"])
    live = set(idx[pd.to_datetime(idx.last_date) >= TEST_START].series_id)
    t = params.series[params.series.series_id.isin(live)]
    hsa = t[t.geo_level == "hsa"]
    keep = [g.sample(min(HSA_PER_WORLD, len(g)), random_state=int(rng.integers(1 << 31)))
            for _, g in hsa.groupby("disease")]
    return pd.concat([t[t.geo_level != "hsa"]] + keep)


def augment_calendar(params: Params) -> pd.DatetimeIndex:
    idx = pd.read_csv(OUT.parent.parent / "data" / "series_index.csv", usecols=["first_date"])
    first = max(pd.Timestamp(idx.first_date.min()), pd.Timestamp("2010-07-03"))
    first = first + pd.Timedelta(days=(5 - first.dayofweek) % 7)        # Saturday week ends
    return pd.date_range(first, TEST_START - pd.Timedelta(days=1), freq="7D")


def generate(sample: str, worlds: int | None = None) -> None:
    which, mode, stress, seed0, uid0, n_worlds = SAMPLES[sample]
    n_worlds = worlds or n_worlds
    params = Params.load(which)
    out = OUT / sample
    out.mkdir(parents=True, exist_ok=True)
    frames, metas, uid = [], [], uid0
    t0 = time.time()
    for wi in range(n_worlds):
        rng = np.random.default_rng(seed0 + wi)
        wid = f"{sample.upper()}{wi:02d}"
        if sample == "augment":
            cal = augment_calendar(params)
            syn = simulate_series(params, params.series, cal, seed0 + wi, wid, mode, stress)
            # keep each template's real coverage window only
            idx = pd.read_csv(OUT.parent.parent / "data" / "series_index.csv",
                              usecols=["series_id", "first_date"]).set_index("series_id").first_date
            syn = syn[syn.date >= pd.to_datetime(syn.template.map(idx)).to_numpy()]
            rows, meta = segment_rows(syn, uid)
        else:
            syn = simulate_series(params, holdout_templates(params, rng), HOLDOUT_CAL, seed0 + wi, wid, mode,
                                  stress)
            rows, meta = segment_rows(syn, uid, HOLDOUT_SEASONS)
        uid += len(rows)
        frames.append(rows)
        metas.append(meta)
        print(f"{wid}: {syn.series_id.nunique()} series, {len(rows)} outbreaks ({time.time() - t0:.0f}s)", flush=True)
    rows, meta = pd.concat(frames, ignore_index=True), pd.concat(metas, ignore_index=True)
    meta["sample"] = sample
    rows.to_csv(out / "outbreaks.csv", index=False)
    meta.to_csv(out / "outbreaks_meta.csv", index=False)
    if sample != "augment":
        scored_like_real(rows, meta, seed0).to_csv(out / "scored.csv", index=False)
    print(rows.merge(meta, on="unique_id").groupby(["disease", "source", "geo_level"]).size().to_string())


def scored_like_real(rows: pd.DataFrame, meta: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Per stratum, as many synthetic outbreaks as the real scored hold-out set has."""
    from ..baselines.data import load_meta, scored_sample
    n_real = scored_sample(load_meta()).groupby("stratum").size()
    m = meta.merge(rows[["unique_id", "disease"]], on="unique_id")
    m["stratum"] = m.disease + "|" + m.source + "|" + m.geo_level
    rng = np.random.default_rng(seed)
    parts = []
    for st, n in n_real.items():
        g = m[m.stratum == st].sort_values("unique_id")
        if len(g) < n:
            print(f"warning: stratum {st} has {len(g)} synthetic outbreaks, real scored set has {n}")
        idx = rng.choice(len(g), size=min(n, len(g)), replace=False)
        parts.append(g.iloc[np.sort(idx)])
    return pd.concat(parts)[["unique_id", "stratum", "world", "template", "season"]]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sample", choices=sorted(SAMPLES))
    ap.add_argument("--worlds", type=int, default=None)
    a = ap.parse_args(argv)
    generate(a.sample, a.worlds)


if __name__ == "__main__":
    main()
