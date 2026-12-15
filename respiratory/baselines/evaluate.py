"""Aggregate per-target scores into the benchmark tables.

    python -m respiratory.baselines.evaluate

Every model of a comparison is scored on the same targets (inner join on outbreak, origin and horizon).
Overall scores weight each (disease, source, geo_level) stratum equally:

* relative WIS = exp(mean over strata of log(mean WIS_model / mean WIS_persistence)), < 1 beats persistence.
  With all models on the same targets this equals the pairwise geometric-mean ratio of Cramer et al.
  rescaled by the baseline;
* NWIS = mean over strata of mean (WIS + 1e-6)/(y + 1e-6), only for targets >= 10% of their outbreak's peak;
* coverage of the 50% and 95% intervals, bias and MAE (relative to persistence, like WIS) likewise.

95% intervals come from B bootstrap draws of outbreaks within strata; P(rank) is the share of draws in which
a model has a lower relative WIS than the next model in the table.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .common import OUT
from .data import load_meta

B = 1000
SEED = 7
KEYS = ["unique_id", "origin", "horizon"]


def load_scores(split: str, models: list[str], local_split: str = "temporal") -> pd.DataFrame:
    """Scores of `models` on `split`, restricted to the targets every model has. Local models do not
    train, so their temporal-split forecasts are reused for every split."""
    frames = []
    for m in models:
        p = OUT / "scores" / f"{m}__{split}.parquet"
        if not p.exists():
            p = OUT / "scores" / f"{m}__{local_split}.parquet"
        frames.append(pd.read_parquet(p).assign(model=m))
    common = frames[0][KEYS]
    for f in frames[1:]:
        common = common.merge(f[KEYS], on=KEYS)
    df = pd.concat([f.merge(common, on=KEYS) for f in frames], ignore_index=True)
    meta = load_meta().set_index("unique_id")
    df["stratum"] = df.unique_id.map(meta.stratum)
    df["disease"] = df.unique_id.map(meta.disease)
    df["source"] = df.unique_id.map(meta.source)
    df["geo_level"] = df.unique_id.map(meta.geo_level)
    return df


def _per_outbreak(df: pd.DataFrame) -> pd.DataFrame:
    d = df.assign(nwis_v=np.where(df.nwis_ok, df.nwis, 0.0), nwis_n=df.nwis_ok.astype(float), n=1.0)
    return d.groupby(["model", "stratum", "unique_id"])[["wis", "ae", "cov50", "cov95", "bias", "nwis_v", "nwis_n", "n"]].sum()


def summarize(df: pd.DataFrame, models: list[str], baseline: str = "persistence", boot: bool = True) -> pd.DataFrame:
    po = _per_outbreak(df)
    strata = sorted(df.stratum.unique())
    rng = np.random.default_rng(SEED)
    # bootstrap weights per stratum: (B+1, n_outbreaks), row 0 = the observed sample
    weights = {}
    for s in strata:
        ids = np.sort(df.loc[df.stratum == s, "unique_id"].unique())
        w = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=B) if boot else np.empty((0, len(ids)))
        weights[s] = (ids, np.vstack([np.ones(len(ids)), w]))

    def stratum_means(m):
        out = {}
        for s in strata:
            ids, w = weights[s]
            x = po.loc[(m, s)].reindex(ids)
            n = w @ x.n.to_numpy()
            out[s] = {k: (w @ x[k].to_numpy()) / n for k in ["wis", "ae", "cov50", "cov95", "bias"]}
            nn = w @ x.nwis_n.to_numpy()
            out[s]["nwis"] = np.where(nn > 0, (w @ x.nwis_v.to_numpy()) / np.maximum(nn, 1), np.nan)
        return out

    sm = {m: stratum_means(m) for m in models}
    rows, rel_draws = [], {}
    for m in models:
        rel = np.exp(np.mean([np.log(sm[m][s]["wis"] / sm[baseline][s]["wis"]) for s in strata], axis=0))
        rmae = np.exp(np.mean([np.log(sm[m][s]["ae"] / sm[baseline][s]["ae"]) for s in strata], axis=0))
        rel_draws[m] = rel
        r = {"model": m, "rel_wis": rel[0], "rel_mae": rmae[0]}
        for k in ["nwis", "cov50", "cov95", "bias"]:
            v = np.nanmean([sm[m][s][k] for s in strata], axis=0)
            r[k] = v[0]
            if boot:
                r[f"{k}_lo"], r[f"{k}_hi"] = np.nanpercentile(v[1:], [2.5, 97.5])
        if boot:
            r["rel_wis_lo"], r["rel_wis_hi"] = np.percentile(rel[1:], [2.5, 97.5])
            r["rel_mae_lo"], r["rel_mae_hi"] = np.percentile(rmae[1:], [2.5, 97.5])
        rows.append(r)
    t = pd.DataFrame(rows).sort_values("rel_wis").reset_index(drop=True)
    if boot:
        order = list(t.model)
        t["p_beats_next"] = [np.mean(rel_draws[a][1:] < rel_draws[b][1:]) for a, b in zip(order, order[1:])] + [np.nan]
    t["n_targets"] = len(df) // len(models)
    t["n_outbreaks"] = df.unique_id.nunique()
    t["n_strata"] = len(strata)
    return t


def by(df, models, col, baseline="persistence"):
    out = []
    for v, g in df.groupby(col):
        s = summarize(g, models, baseline, boot=False)
        out.append(s.assign(**{col: v}))
    return pd.concat(out, ignore_index=True)


def peak_phase(df: pd.DataFrame) -> pd.Series:
    meta = load_meta().set_index("unique_id")
    import pandas as pd_
    wide = pd_.read_csv(__import__("respiratory.baselines.data", fromlist=["DATA"]).DATA / "outbreaks_respiratory.csv",
                        usecols=["unique_id", "start_date"]).set_index("unique_id")
    start = pd_.to_datetime(df.unique_id.map(wide.start_date))
    peak = pd_.to_datetime(df.unique_id.map(meta.peak_date))
    target = start + pd_.to_timedelta(7 * (df.origin + df.horizon), "D")
    return np.where(target <= peak, "pre-peak", "post-peak")
