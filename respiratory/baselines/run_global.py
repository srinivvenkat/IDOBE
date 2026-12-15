"""Global and spatio-temporal tracks.

    python -m respiratory.baselines.run_global tune  --models NHITS MLP TFT [--trials 10 10 6]
    python -m respiratory.baselines.run_global run   --models MLP NHITS TFT --splits temporal random xpath-RSV ...
    python -m respiratory.baselines.run_global spatial --models NHITS TFT

Hyperparameters are tuned once per model with Optuna (TPE, TRIALS trials, study kept in output/tuning/optuna.db) on the 2023-24 validation sample, training on
the temporal training seasons, and reused for every split. Final models are trained with SEEDS seeds; the
forecast of each seed is scored, and the median of the seeds' quantiles is saved as the model's forecast.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from . import global_models as gm
from .common import OUT, save_forecasts
from .data import load_meta, load_outbreaks, scored_sample, split
from .tasks import histories, make_tasks
from .validation import Objective, val_sample

SEEDS = (1, 2, 3)
TRIALS = {"MLP": 10, "NHITS": 10, "TFT": 6}   # Optuna budget per model (CPU only)
MAX_STEPS = 1000
TUNED = OUT / "tuning"


def _train_dict(outbreaks, uids):
    return {str(u): outbreaks[u].values for u in uids}


def tune(models, trials):
    import optuna
    import torch
    torch.set_num_threads(4)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    meta = load_meta()
    scored = scored_sample(meta)
    tr, _, _ = split(meta, "temporal", scored)
    obs = load_outbreaks(tr)
    train = _train_dict(obs, tr)
    obj = Objective(val_sample(meta))
    TUNED.mkdir(parents=True, exist_ok=True)
    for name in models:
        def f(trial):
            p = dict(input_size=trial.suggest_int("input_size", 8, 26),
                     learning_rate=trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True),
                     batch_size=trial.suggest_categorical("batch_size", [16, 32, 64]), max_steps=MAX_STEPS)
            nf = gm.fit(name, p, train, seed=0)
            return obj(gm.predict(nf, obj.hist))
        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0),
                                    study_name=name, storage=f"sqlite:///{TUNED / 'optuna.db'}", load_if_exists=True)
        t = time.time()
        done = len([x for x in study.trials if x.state.is_finished()])
        study.optimize(f, n_trials=max(trials.get(name, 10) - done, 0))
        best = dict(study.best_params, max_steps=MAX_STEPS)
        rec = {"model": name, "best": best, "best_value": study.best_value, "trials": [
            {"params": tr_.params, "value": tr_.value} for tr_ in study.trials]}
        (TUNED / f"{name}.json").write_text(json.dumps(rec, indent=1))
        print(f"{name}: best {study.best_value:.3f} {best} ({time.time() - t:.0f}s)", flush=True)


def best_params(name):
    base = "NHITS" if name.startswith("NHITS") else "TFT" if name.startswith("TFT") else name
    return json.loads((TUNED / f"{base}.json").read_text())["best"]


def run(models, splits):
    meta = load_meta()
    scored = scored_sample(meta)
    for sp in splits:
        tr, _, te = split(meta, sp, scored)
        obs = load_outbreaks(np.concatenate([tr, te]))
        train = _train_dict(obs, tr)
        tasks = make_tasks(obs, te)
        hist = histories(obs, tasks)
        for name in models:
            t = time.time()
            qs = []
            for seed in SEEDS:
                nf = gm.fit(name, best_params(name), train, seed=seed)
                q = gm.predict(nf, hist)
                save_forecasts(f"{name}-s{seed}", sp, tasks, q, obs)
                qs.append(q)
            save_forecasts(name, sp, tasks, np.median(qs, axis=0), obs)
            print(f"{name} {sp}: {len(tr)} train, {len(tasks)} origins, {time.time() - t:.0f}s", flush=True)


def spatial(models):
    """State-level targets: each model with and without the spatial / cross-source covariates, both trained
    on the same state-level training outbreaks."""
    from .spatial import EXOG_NAMES, CovariateBank
    meta = load_meta()
    scored = scored_sample(meta)
    tr, _, te = split(meta, "temporal", scored)
    state = set(meta[meta.geo_level == "state"].unique_id)
    tr = np.array([u for u in tr if u in state])
    te = np.array([u for u in te if u in state])
    obs = load_outbreaks(np.concatenate([tr, te]))
    bank = CovariateBank()
    cov = {u: bank.covariates(obs[u]) for u in np.concatenate([tr, te])}
    train = _train_dict(obs, tr)
    train_x = {str(u): cov[u] for u in tr}
    tasks = make_tasks(obs, te)
    hist = histories(obs, tasks)
    xhist = [cov[u][: o + 1] for u, o in zip(tasks.unique_id, tasks.origin)]
    for name in models:
        t = time.time()
        for label, use_x in ((f"{name}-state", False), (f"{name}-spatial", True)):
            qs = []
            for seed in SEEDS:
                if use_x:
                    nf = gm.fit(name, best_params(name), train, train_x, EXOG_NAMES, seed=seed)
                    q = gm.predict(nf, hist, xhist, EXOG_NAMES)
                else:
                    nf = gm.fit(name, best_params(name), train, seed=seed)
                    q = gm.predict(nf, hist)
                save_forecasts(f"{label}-s{seed}", "spatial", tasks, q, obs)
                qs.append(q)
            save_forecasts(label, "spatial", tasks, np.median(qs, axis=0), obs)
        print(f"{name} spatial: {len(tr)} train, {len(tasks)} origins, {time.time() - t:.0f}s", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tune", "run", "spatial"])
    ap.add_argument("--models", nargs="+", default=["MLP", "NHITS", "TFT"])
    ap.add_argument("--splits", nargs="+", default=["temporal"])
    ap.add_argument("--trials", type=int, nargs="+", default=None,
                    help="trials per model, in --models order (default: TRIALS)")
    a = ap.parse_args(argv)
    if a.cmd == "tune":
        tune(a.models, dict(zip(a.models, a.trials)) if a.trials else TRIALS)
    elif a.cmd == "run":
        run(a.models, a.splits)
    else:
        spatial(a.models)


if __name__ == "__main__":
    main()
