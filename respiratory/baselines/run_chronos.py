"""Zero-shot Chronos-2 (amazon/chronos-2) on the scored hold-out outbreaks.

    python -m respiratory.baselines.run_chronos

The model has not been trained or tuned on IDOBE, so one run serves every split: its scores are saved under
each split name for the comparisons. Chronos-2 predicts quantiles 0.01, 0.05, ..., 0.95, 0.99; the hub
levels 0.025 and 0.975 are interpolated by the pipeline.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from .common import save_forecasts
from .data import H, load_meta, load_outbreaks, scored_sample, split
from .scoring import QUANTILES, tidy_quantiles
from .tasks import histories, make_tasks

MODEL = "amazon/chronos-2"
SPLITS = ["temporal", "random", "xpath-COVID-19", "xpath-INFLUENZA", "xpath-RSV"]


def forecast(hist, batch_size=256):
    from chronos import Chronos2Pipeline
    torch.manual_seed(0)
    pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cpu")
    q, _ = pipe.predict_quantiles([torch.tensor(x, dtype=torch.float32) for x in hist], prediction_length=H,
                                  quantile_levels=list(QUANTILES), batch_size=batch_size)
    return tidy_quantiles(np.stack([x[0].numpy() for x in q]).astype(float))


def main():
    meta = load_meta()
    scored = scored_sample(meta)
    obs = load_outbreaks(scored.unique_id)
    tasks = make_tasks(obs, scored.unique_id)
    t = time.time()
    q = forecast(histories(obs, tasks))
    print(f"chronos-2: {len(tasks)} origins in {time.time() - t:.0f}s", flush=True)
    for sp in SPLITS:
        te = set(split(meta, sp, scored)[2])
        keep = tasks.unique_id.isin(te).to_numpy()
        save_forecasts("Chronos2", sp, tasks[keep].reset_index(drop=True), q[keep], obs)


if __name__ == "__main__":
    main()
