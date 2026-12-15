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
    """'pre-peak' if the target week is on or before the outbreak's core peak week, else 'post-peak'."""
    meta = load_meta().set_index("unique_id")
    start = pd.to_datetime(df.unique_id.map(meta.start_date))
    peak = pd.to_datetime(df.unique_id.map(meta.peak_date))
    target = start + pd.to_timedelta(7 * (df.origin + df.horizon), "D")
    return np.where(target <= peak, "pre-peak", "post-peak")


# ----------------------------------------------------------------------------- tables
RESULTS = OUT.parent / "results"
TABLES = OUT.parents[2] / "writeup" / "tables"
LOCAL = ["persistence", "arima", "ets", "renewal"]
GLOBAL = ["MLP", "NHITS", "TFT", "Chronos2"]
LABEL = {"persistence": "Persistence", "arima": "ARIMA", "ets": "ETS", "renewal": "$R_t$-renewal",
         "MLP": "MLP", "NHITS": "N-HiTS", "TFT": "TFT", "Chronos2": "Chronos-2 (zero-shot)",
         "NHITS-state": "N-HiTS", "NHITS-spatial": "N-HiTS + spatial", "TFT-state": "TFT",
         "TFT-spatial": "TFT + spatial"}
TRACK = {**{m: "Local" for m in LOCAL}, **{m: "Global" for m in GLOBAL}}
SPLITS = ["temporal", "random", "xpath-COVID-19", "xpath-INFLUENZA", "xpath-RSV"]


def _available(models, split):
    return [m for m in models if (OUT / "scores" / f"{m}__{split}.parquet").exists()
            or (m in LOCAL and (OUT / "scores" / f"{m}__temporal.parquet").exists())]


def _ci(r, k, fmt="{:.2f}"):
    return f"{fmt.format(r[k])} [{fmt.format(r[k + '_lo'])}, {fmt.format(r[k + '_hi'])}]"


def main_table(t: pd.DataFrame) -> str:
    lines = [r"\begin{tabular}{llcccccc}", r"\toprule",
             r"Track & Model & Rel.\ WIS [95\% CI] & Rel.\ MAE & NWIS & Cov.\ 50\% & Cov.\ 95\% & Bias \\",
             r"\midrule"]
    t = t.assign(track=t.model.map(TRACK)).sort_values(["track", "rel_wis"], ascending=[False, True])
    prev = None
    for _, r in t.iterrows():
        if prev is not None and r.track != prev:
            lines.append(r"\midrule")
        lines.append(f"{r.track if r.track != prev else ''} & {LABEL[r.model]} & {_ci(r, 'rel_wis')} & "
                     f"{r.rel_mae:.2f} & {r.nwis:.2f} & {r.cov50:.2f} & {r.cov95:.2f} & {r.bias:.2f} \\\\")
        prev = r.track
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def wide_table(t: pd.DataFrame, col: str, colfmt=None, header=None) -> str:
    p = t.pivot(index="model", columns=col, values="rel_wis")
    order = [m for m in LOCAL + GLOBAL + list(p.index) if m in p.index]
    p = p.loc[list(dict.fromkeys(order))]
    cols = list(p.columns)
    lines = [r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
             "Model & " + " & ".join(header(c) if header else str(c) for c in cols) + r" \\", r"\midrule"]
    best = p.min(axis=0)
    for m, row in p.iterrows():
        cells = [(r"\textbf{%.2f}" if v == best[c] else "%.2f") % v if np.isfinite(v) else "--"
                 for c, v in row.items()]
        lines.append(f"{LABEL.get(m, m)} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    out = {}
    # 1. temporal hold-out, all models
    ms = _available(LOCAL + GLOBAL, "temporal")
    df = load_scores("temporal", ms)
    t = summarize(df, ms)
    t.to_csv(RESULTS / "temporal_overall.csv", index=False)
    (TABLES / "results_overall.tex").write_text(main_table(t))
    hz = by(df, ms, "horizon")
    hz.to_csv(RESULTS / "temporal_by_horizon.csv", index=False)
    (TABLES / "results_by_horizon.tex").write_text(wide_table(hz, "horizon", header=lambda h: f"$h={h}$"))
    df["phase"] = peak_phase(df)
    ph = by(df, ms, "phase")
    ph.to_csv(RESULTS / "temporal_by_phase.csv", index=False)
    lv = by(df, ms, "geo_level")
    lv.to_csv(RESULTS / "temporal_by_level.csv", index=False)
    src = by(df, ms, "source")
    src.to_csv(RESULTS / "temporal_by_source.csv", index=False)
    dis = by(df, ms, "disease")
    dis.to_csv(RESULTS / "temporal_by_disease.csv", index=False)
    lvsrc = pd.concat([lv.rename(columns={"geo_level": "group"}), src.rename(columns={"source": "group"}),
                       ph.rename(columns={"phase": "group"})])
    order = ["national", "hhs_region", "state", "hsa", "ILINET", "NHSN", "NSSP", "RESP_NET", "pre-peak", "post-peak"]
    lvsrc["group"] = pd.Categorical(lvsrc.group, order, ordered=True)
    names = {"national": "Nat.", "hhs_region": "HHS", "state": "State", "hsa": "HSA", "ILINET": "ILINet",
             "NHSN": "NHSN", "NSSP": "NSSP", "RESP_NET": "RESP-NET", "pre-peak": "Pre-peak", "post-peak": "Post-peak"}
    (TABLES / "results_by_group.tex").write_text(wide_table(lvsrc.sort_values("group"), "group", header=names.get))
    # 2. leakage and cross-pathogen: relative WIS of global models under each split, same targets per split
    rows = []
    for sp in SPLITS:
        ms_sp = _available(["persistence"] + GLOBAL, sp)
        if len(ms_sp) < 2:
            continue
        s = summarize(load_scores(sp, ms_sp), ms_sp)
        rows.append(s.assign(split=sp))
        if sp.startswith("xpath-"):   # same pathogen, trained with it (temporal split), for the gap
            d = load_scores("temporal", ms_sp)
            d = d[d.disease.map(lambda x: "INFLUENZA" if x == "ILI" else x) == sp.split("-", 1)[1]]
            rows.append(summarize(d, ms_sp).assign(split=f"temporal-{sp.split('-', 1)[1]}"))
    if rows:
        lk = pd.concat(rows)
        lk.to_csv(RESULTS / "splits.csv", index=False)
        lk = lk[lk.model != "persistence"]
        hdr = {"temporal": "Temporal", "random": "Random (v1)", "xpath-COVID-19": "COVID-19 (x)",
               "temporal-COVID-19": "COVID-19 (t)", "xpath-INFLUENZA": "Flu/ILI (x)",
               "temporal-INFLUENZA": "Flu/ILI (t)", "xpath-RSV": "RSV (x)", "temporal-RSV": "RSV (t)"}
        lk["split"] = pd.Categorical(lk.split, list(hdr), ordered=True)
        (TABLES / "results_splits.tex").write_text(wide_table(lk.sort_values("split"), "split", header=hdr.get))
    # 3. spatio-temporal track
    sm = [m for m in ["persistence", "NHITS-state", "NHITS-spatial", "TFT-state", "TFT-spatial"]
          if (OUT / "scores" / f"{m}__spatial.parquet").exists() or m == "persistence"]
    if len(sm) > 1:
        d = load_scores("spatial", sm)
        s = summarize(d, sm)
        s.to_csv(RESULTS / "spatial.csv", index=False)
        out["spatial"] = s
        (TABLES / "results_spatial.tex").write_text(_spatial_table(s))
    # 4. full-season track
    fm = [m for m in LOCAL + GLOBAL if (OUT / "scores" / f"{m}__fullseason.parquet").exists()]
    if len(fm) > 1:
        frames = []
        for m in fm:
            f = pd.read_parquet(OUT / "scores" / f"{m}__fullseason.parquet")
            frames.append(f)
        d = pd.concat(frames, ignore_index=True)
        common = d.groupby(KEYS).model.nunique()
        keep = common[common == len(fm)].index
        d = d.set_index(KEYS).loc[keep].reset_index()
        meta = load_meta().drop_duplicates("series_id").set_index("series_id")
        d["disease"] = d.series_id.map(meta.disease)
        s = summarize(d, fm)
        s.to_csv(RESULTS / "fullseason.csv", index=False)
        (TABLES / "results_fullseason.tex").write_text(_spatial_table(s))
    print(t[["model", "rel_wis", "rel_wis_lo", "rel_wis_hi", "cov50", "cov95"]].round(3).to_string())


def _spatial_table(s: pd.DataFrame) -> str:
    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             r"Model & Rel.\ WIS [95\% CI] & Rel.\ MAE & Cov.\ 50\% & Cov.\ 95\% & Bias \\", r"\midrule"]
    for _, r in s.iterrows():
        lines.append(f"{LABEL.get(r.model, r.model)} & {_ci(r, 'rel_wis')} & {r.rel_mae:.2f} & {r.cov50:.2f} & "
                     f"{r.cov95:.2f} & {r.bias:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
