"""Validate synthetic hold-out samples against the real hold-out outbreaks, stratum by stratum.

    python -m respiratory.synthetic.validate                 # holdout and stress samples, plus the FPCA arm

Reference: real outbreaks peaking in 2024-25 or 2025-26 (the real hold-out). Per (disease, source, geo_level)
stratum the real hold-out is split in two halves A and B (at most 300 each). Every candidate sample is
subsampled to |A| and compared with A:

* renewal (in-distribution) and renewal (stress): this generator's samples;
* fpca+: the improved FPCA comparison arm (`fpca.py`), fitted on the same seasons;
* null, real B: the other half of the real hold-out (sampling noise only: what "indistinguishable" looks like);
* null, real 2022-24: real outbreaks of the generator's fitting seasons (season-to-season change: a
  generator fitted on earlier seasons cannot be expected to beat this).

Checks (features and tests from synthetic/validate.py): classifier two-sample test (gradient boosting,
5-fold ROC AUC, all 16 shape, noise, count and scale features), and per-feature KS against the 95th
percentile of the real-vs-real KS null. Strata with fewer than 60 real hold-out outbreaks are pooled into
one group. Nearest-neighbour memorization check on the pooled samples.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .common import OUT
from .legacy import features

CAP = 300
MIN_STRATUM = 60
TEST_SEASONS = ("2024-25", "2025-26")
FIT_SEASONS = ("2022-23", "2023-24")
SEED = 7


def load_real():
    from ..baselines.data import DATA
    meta = pd.read_csv(DATA / "outbreaks_respiratory_meta.csv", dtype={"location_fips": str, "target": str})
    rows = pd.read_csv(DATA / "outbreaks_respiratory.csv")
    rows = rows.merge(meta[["unique_id", "source", "geo_level", "season"]], on="unique_id")
    rows["stratum"] = rows.disease + "|" + rows.source + "|" + rows.geo_level
    return rows, meta


def load_sample(name: str) -> pd.DataFrame:
    d = OUT / name
    rows = pd.read_csv(d / "outbreaks.csv")
    meta = pd.read_csv(d / "outbreaks_meta.csv", usecols=["unique_id", "source", "geo_level", "season"])
    rows = rows.merge(meta, on="unique_id")
    rows["stratum"] = rows.disease + "|" + rows.source + "|" + rows.geo_level
    return rows


def group_of(strata: pd.Series, big: set) -> pd.Series:
    return strata.where(strata.isin(big), "small strata (pooled)")


def compare(A: pd.DataFrame, cands: dict, metrics: list, rng) -> list[dict]:
    V = features()
    out = []
    for name, C in cands.items():
        if len(C) < 20:
            continue
        C = C.iloc[rng.permutation(len(C))[:len(A)]]
        a = A.iloc[:len(C)]
        auc = V.c2st_auc(a, C, metrics, SEED)
        ks = V.ks_with_null(A, C, metrics, 20, rng)
        out.append({"sample": name, "n": len(C), "auc": round(auc, 3),
                    "auc_core": round(V.c2st_auc(a, C, V.CORE_METRICS, SEED), 3),
                    "ks_pass_rate": round(float(ks["pass"].mean()), 3),
                    "ks_fail": ",".join(ks.loc[~ks["pass"], "metric"])})
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", nargs="+", default=["holdout", "stress"])
    a = ap.parse_args(argv)
    V = features()
    metrics = V.ALL_METRICS
    rng = np.random.default_rng(SEED)
    real, meta = load_real()
    test = real[real.season.isin(TEST_SEASONS)]
    past = real[real.season.isin(FIT_SEASONS)]
    counts = test.stratum.value_counts()
    big = set(counts[counts >= MIN_STRATUM].index)

    samples = {f"renewal ({'in-dist' if s == 'holdout' else s})": load_sample(s) for s in a.samples}
    from .fpca import generate as fpca_generate
    fp = fpca_generate(real.drop(columns=["source", "geo_level", "season", "stratum"]), meta,
                       {st: int(min(n, 2 * CAP)) for st, n in counts.items()}, seed=SEED)
    samples["fpca+"] = fp
    feats = {k: pd.concat([v[["stratum"]], V.compute_metrics(v, extra=True)], axis=1) for k, v in samples.items()}
    ft = pd.concat([test[["stratum"]], V.compute_metrics(test, extra=True)], axis=1)
    fpast = pd.concat([past[["stratum"]], V.compute_metrics(past, extra=True)], axis=1)
    for f in [ft, fpast, *feats.values()]:
        f["group"] = group_of(f.stratum, big)

    rows = []
    for grp in sorted(set(ft.group)):
        R = ft[ft.group == grp]
        R = R.iloc[rng.permutation(len(R))[:2 * CAP]]
        h = len(R) // 2
        A, B = R.iloc[:h], R.iloc[h:2 * h]
        cands = {"null, real B": B, "null, real 2022-24": fpast[fpast.group == grp]}
        cands.update({k: f[f.group == grp] for k, f in feats.items()})
        for r in compare(A, cands, metrics, rng):
            rows.append({"group": grp, "n_real_holdout": int((ft.group == grp).sum()), **r})
        print(grp, flush=True)
    rep = pd.DataFrame(rows)
    out = OUT / "validation"
    out.mkdir(parents=True, exist_ok=True)
    rep.to_csv(out / "by_stratum.csv", index=False)

    # pooled over strata, synthetic matched to the real hold-out's stratum mix
    pooled, imps = [], {}
    R = ft.iloc[rng.permutation(len(ft))]
    h = len(R) // 2
    A, B = R.iloc[:h], R.iloc[h:2 * h]
    mix = A.group.value_counts()

    def matched(f):
        parts = []
        for g, n in mix.items():
            x = f[f.group == g]
            if len(x):
                parts.append(x.iloc[rng.choice(len(x), size=n, replace=len(x) < n)])
        return pd.concat(parts)
    cands = {"null, real B": B, "null, real 2022-24": matched(fpast), **{k: matched(f) for k, f in feats.items()}}
    for name, C in cands.items():
        pooled.append({"sample": name, "auc": round(V.c2st_auc(A, C, metrics, SEED), 3),
                       "auc_core": round(V.c2st_auc(A, C, V.CORE_METRICS, SEED), 3)})
        if name.startswith(("renewal", "fpca")):
            imps[name] = V.c2st_importances(A, C, metrics, SEED).head(5).round(4).to_dict()
    mem = {k: V.memorization(test, s[s.stratum.isin(set(test.stratum))].sample(min(len(s), 5000), random_state=SEED),
                             SEED) for k, s in samples.items()}
    summary = {"pooled": pooled, "top_features": imps, "memorization": mem,
               "medians_by_stratum": rep[rep.group != "small strata (pooled)"].groupby("sample")[
                   ["auc", "auc_core", "ks_pass_rate"]].median().round(3).to_dict("index")}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(rep.pivot_table(index="group", columns="sample", values="auc").round(2).to_string())
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
