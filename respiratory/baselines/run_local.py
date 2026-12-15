"""Run the local-track baselines on the scored hold-out outbreaks.

    python -m respiratory.baselines.run_local [--models persistence arima ets renewal]

Writes hubverse model output to respiratory/baselines/output/model-output/<model>/temporal.parquet and
per-target scores to respiratory/baselines/output/scores/<model>__temporal.parquet.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from . import local_models as lm
from .common import OUT, save_forecasts
from .data import load_meta, load_outbreaks, scored_sample
from .tasks import histories, make_tasks

MODELS = ["persistence", "arima", "ets", "renewal"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS)
    args = ap.parse_args(argv)
    meta = load_meta()
    scored = scored_sample(meta)
    obs = load_outbreaks(scored.unique_id)
    tasks = make_tasks(obs, scored.unique_id)
    hist = histories(obs, tasks)
    info = scored.set_index("unique_id").loc[tasks.unique_id]
    for m in args.models:
        t = time.time()
        if m == "persistence":
            q = lm.persistence(hist)
        elif m == "arima":
            q = lm.arima(hist)
        elif m == "ets":
            q = lm.ets(hist)
        elif m == "renewal":
            q = lm.renewal(hist, list(info.disease), list(info.source))
        save_forecasts(m, "temporal", tasks, q, obs)
        print(f"{m}: {len(tasks)} origins in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
