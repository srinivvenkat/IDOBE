"""Do baseline rankings on the synthetic hold-out agree with the real hold-out? Does augmentation help?

    python -m respiratory.synthetic.rankings run        # forecasts and scores (CPU, about 30 minutes)
    python -m respiratory.synthetic.rankings evaluate   # tables in respiratory/synthetic/results/

`run` applies every baseline of the temporal track, exactly as in respiratory/baselines (same tuned
hyperparameters, seeds, quantiles, origins and scorer), to the scored synthetic samples (`scored.csv` of
`holdout` and `stress`: per stratum as many outbreaks as the real scored set). Global models are trained on
the real temporal training seasons, as for the real hold-out, and are not shown synthetic data. Chronos-2 is
zero-shot. The real hold-out is re-scored in the same run for the models that are retrained here.

Augmentation: NHITS and MLP are also trained on the real training outbreaks plus synthetic `augment`
outbreaks (training-era worlds, never the hold-out seasons), either the whole sample (about 70,000, `+aug`) or
a random quarter as many as the real training outbreaks (`+aug25`), with the same tuned hyperparameters and
training budget, and scored on the real hold-out.

`evaluate` computes relative WIS (strata weighted equally, 1,000 bootstrap draws within strata) per sample,
and Kendall's tau between the model order on the real hold-out and on each synthetic sample, with a
bootstrap interval from paired draws.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from ..baselines import global_models as gm
from ..baselines import local_models as lm
from ..baselines.common import score_frame
from ..baselines.data import Outbreak, load_meta, load_outbreaks, scored_sample, split
from ..baselines.run_global import SEEDS, best_params
from ..baselines.tasks import histories, make_tasks
from .common import OUT

SCORES = OUT / "scores"
RESULTS = OUT.parent / "results"
LOCAL = ["persistence", "arima", "ets", "renewal"]
GLOBAL = ["MLP", "NHITS", "TFT"]
AUGMENTED = ["MLP", "NHITS"]
# synthetic training outbreaks added, as a multiple of the real training outbreaks (None = the whole sample)
AUG_DOSES = {"+aug": None, "+aug25": 0.25}
SAMPLES = ["holdout", "stress"]


def load_synthetic(sample: str) -> tuple[dict[int, Outbreak], pd.DataFrame]:
    d = OUT / sample
    scored = pd.read_csv(d / "scored.csv")
    rows = pd.read_csv(d / "outbreaks.csv").set_index("unique_id").loc[scored.unique_id]
    meta = pd.read_csv(d / "outbreaks_meta.csv", dtype={"location_fips": str}).set_index("unique_id")
    cols = [str(i) for i in range(60)]
    out = {}
    for uid, r in rows.iterrows():
        v = r[cols].to_numpy(float)
        v = v[~np.isnan(v)]
        m = meta.loc[uid]
        out[uid] = Outbreak(uid, v, pd.date_range(r.start_date, periods=len(v), freq="7D"),
                            np.zeros(len(v), bool), r.disease, m.source, m.geo_level, m.location_fips,
                            m.series_id, m.season)
    info = scored.assign(disease=[out[u].disease for u in scored.unique_id],
                         source=[out[u].source for u in scored.unique_id])
    return out, info


def augment_train() -> dict[str, np.ndarray]:
    rows = pd.read_csv(OUT / "augment" / "outbreaks.csv")
    v = rows[[str(i) for i in range(60)]].to_numpy(float)
    return {f"syn{u}": x[~np.isnan(x)] for u, x in zip(rows.unique_id, v)}


def _save(model, sample, tasks, q, obs):
    SCORES.mkdir(parents=True, exist_ok=True)
    score_frame(model, sample, tasks, q, obs).to_parquet(SCORES / f"{model}__{sample}.parquet", index=False)


def run(models=None, include_augmented=True, augment_only=False):
    meta = load_meta()
    scored = scored_sample(meta)
    tr, _, te = split(meta, "temporal", scored)
    real = load_outbreaks(np.concatenate([tr, te]))
    train = {str(u): real[u].values for u in tr}
    sets = {"real": (real, scored.set_index("unique_id").loc[te].reset_index())}
    for s in SAMPLES:
        sets[s] = load_synthetic(s)
    tasks, hists = {}, {}
    for k, (obs, info) in sets.items():
        tasks[k] = make_tasks(obs, info.unique_id)
        hists[k] = histories(obs, tasks[k])
    models = [] if augment_only else (models or LOCAL + ["Chronos2"] + GLOBAL)
    for m in models:
        t = time.time()
        if m in LOCAL or m == "Chronos2":
            for k in SAMPLES:
                obs, info = sets[k]
                h = hists[k]
                if m == "persistence":
                    q = lm.persistence(h)
                elif m == "arima":
                    q = lm.arima(h)
                elif m == "ets":
                    q = lm.ets(h)
                elif m == "renewal":
                    d = info.set_index("unique_id").loc[tasks[k].unique_id]
                    q = lm.renewal(h, list(d.disease), list(d.source))
                else:
                    from ..baselines.run_chronos import forecast
                    q = forecast(h)
                _save(m, k, tasks[k], q, obs)
        else:
            qs = {k: [] for k in sets}
            for seed in SEEDS:
                nf = gm.fit(m, best_params(m), train, seed=seed)
                for k in sets:
                    qs[k].append(gm.predict(nf, hists[k]))
            for k in sets:
                _save(m, k, tasks[k], np.median(qs[k], axis=0), sets[k][0])
        print(f"{m}: {time.time() - t:.0f}s", flush=True)
    if include_augmented:
        syn = augment_train()
        keys = np.array(sorted(syn))
        for suffix, dose in AUG_DOSES.items():
            if dose is not None:
                pick = np.random.default_rng(1).choice(keys, size=int(dose * len(train)), replace=False)
                extra = {k: syn[k] for k in pick}
            else:
                extra = syn
            aug = {**train, **extra}
            for m in AUGMENTED:
                t = time.time()
                qs = []
                for seed in SEEDS:
                    nf = gm.fit(m, best_params(m), aug, seed=seed)
                    qs.append(gm.predict(nf, hists["real"]))
                _save(f"{m}{suffix}", "real", tasks["real"], np.median(qs, axis=0), real)
                print(f"{m}{suffix}: {len(aug)} training series, {time.time() - t:.0f}s", flush=True)
        # real-hold-out persistence for the augmentation table (same targets as the real benchmark)
        _save("persistence", "real", tasks["real"], lm.persistence(hists["real"]), real)


# ------------------------------------------------------------------------------------------------ evaluate
def _strata(sample: str) -> pd.Series:
    if sample == "real":
        return load_meta().set_index("unique_id").stratum
    return pd.read_csv(OUT / sample / "scored.csv").set_index("unique_id").stratum


def scores(sample: str, models: list[str]) -> pd.DataFrame:
    frames = [pd.read_parquet(SCORES / f"{m}__{sample}.parquet").assign(model=m) for m in models]
    keys = ["unique_id", "origin", "horizon"]
    common = frames[0][keys]
    for f in frames[1:]:
        common = common.merge(f[keys], on=keys)
    df = pd.concat([f.merge(common, on=keys) for f in frames], ignore_index=True)
    st = _strata(sample)
    df["stratum"] = df.unique_id.map(st)
    df["disease"] = df.stratum.str.split("|").str[0]
    return df


def rel_wis_draws(df: pd.DataFrame, models: list[str], B: int = 1000, seed: int = 7) -> pd.DataFrame:
    """(B+1, models) relative WIS against persistence, strata weighted equally; row 0 = observed."""
    po = df.groupby(["model", "stratum", "unique_id"]).agg(wis=("wis", "sum"), n=("wis", "size"))
    rng = np.random.default_rng(seed)
    logs = {m: [] for m in models}
    for s in sorted(df.stratum.unique()):
        ids = np.sort(df.loc[df.stratum == s, "unique_id"].unique())
        w = np.vstack([np.ones(len(ids)), rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=B)])
        base = po.loc[("persistence", s)].reindex(ids)
        bw = (w @ base.wis.to_numpy()) / (w @ base.n.to_numpy())
        for m in models:
            x = po.loc[(m, s)].reindex(ids)
            logs[m].append(np.log((w @ x.wis.to_numpy()) / (w @ x.n.to_numpy()) / bw))
    return pd.DataFrame({m: np.exp(np.mean(v, axis=0)) for m, v in logs.items()})


def kendall(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import kendalltau
    return float(kendalltau(a, b).statistic)


def evaluate():
    from ..baselines.evaluate import summarize
    RESULTS.mkdir(parents=True, exist_ok=True)
    models = LOCAL + ["Chronos2"] + GLOBAL
    real_table = pd.read_csv(OUT.parents[1] / "baselines" / "results" / "temporal_overall.csv").set_index("model")
    draws = {}
    rows = []
    for s in ["real"] + SAMPLES:
        have = [m for m in models if (SCORES / f"{m}__{s}.parquet").exists()]
        if s == "real":   # local models and Chronos-2 are not re-run on the real hold-out: use the benchmark table
            df = scores(s, [m for m in have if m in GLOBAL + ["persistence"]])
        else:
            df = scores(s, have)
        if s != "real":
            t = summarize(df, have)
            t["sample"] = s
            rows.append(t)
            draws[s] = rel_wis_draws(df, have)
    tab = pd.concat(rows, ignore_index=True)
    real = real_table.loc[models, "rel_wis"]
    wide = pd.concat([real.rename("real")] + [t.set_index("model").rel_wis.rename(s)
                                              for s, t in tab.groupby("sample")], axis=1).loc[models]
    wide.round(4).to_csv(RESULTS / "rel_wis_real_vs_synthetic.csv")
    tab.round(4).to_csv(RESULTS / "synthetic_overall.csv", index=False)
    # Kendall tau with a bootstrap interval over the synthetic sample's outbreaks (the real order is held fixed;
    # its own bootstrap intervals are in baselines/results/temporal_overall.csv)
    taus = []
    for s in SAMPLES:
        d = draws[s][models]
        tb = [kendall(real.to_numpy(), d.iloc[i].to_numpy()) for i in range(1, len(d))]
        taus.append({"sample": s, "kendall_tau": kendall(real.to_numpy(), d.iloc[0].to_numpy()),
                     "tau_lo": np.percentile(tb, 2.5), "tau_hi": np.percentile(tb, 97.5),
                     "same_best_model": wide[s].idxmin() == wide["real"].idxmin(),
                     "best_real": wide["real"].idxmin(), "best_synthetic": wide[s].idxmin(),
                     "global_beat_local_all": bool(wide.loc[GLOBAL, s].max() < wide.loc[LOCAL + ["Chronos2"], s].min())})
    taus = pd.DataFrame(taus)
    # by pathogen: tau of the model order within each disease
    byd = []
    real_d = pd.read_csv(OUT.parents[1] / "baselines" / "results" / "temporal_by_disease.csv")
    for s in SAMPLES:
        df = scores(s, models)
        for dis, g in df.groupby("disease"):
            t = summarize(g, models, boot=False).set_index("model").rel_wis
            r = real_d[real_d.disease == dis].set_index("model").rel_wis.reindex(models)
            byd.append({"sample": s, "disease": dis, "kendall_tau": kendall(r.to_numpy(), t.loc[models].to_numpy())})
    pd.concat([taus, pd.DataFrame(byd)], ignore_index=True).round(3).to_csv(RESULTS / "ranking_agreement.csv",
                                                                         index=False)
    # augmentation
    aug_models = ["persistence"] + AUGMENTED + [f"{m}{x}" for m in AUGMENTED for x in AUG_DOSES]
    if all((SCORES / f"{m}__real.parquet").exists() for m in aug_models):
        a = summarize(scores("real", aug_models), aug_models)
        a.round(4).to_csv(RESULTS / "augmentation.csv", index=False)
        print(a[["model", "rel_wis", "rel_wis_lo", "rel_wis_hi", "nwis", "cov95"]].round(3).to_string(index=False))
    print(wide.round(3).to_string())
    print(pd.read_csv(RESULTS / "ranking_agreement.csv").to_string(index=False))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "evaluate"])
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--augment-only", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(a.models, not a.no_augment, a.augment_only)
    else:
        evaluate()


if __name__ == "__main__":
    main()
