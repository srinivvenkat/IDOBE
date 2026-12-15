"""Shared output helpers: hubverse model output and per-target scores."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import H
from .scoring import NWIS_EPS, NWIS_MIN_FRAC, bias, coverage, to_hubverse, wis
from .tasks import truth

OUT = Path(__file__).resolve().parent / "output"


def score_frame(model: str, split: str, tasks: pd.DataFrame, q: np.ndarray, outbreaks) -> pd.DataFrame:
    y, ok = truth(outbreaks, tasks)
    rowmax = np.array([outbreaks[u].values.max() for u in tasks.unique_id])
    n = len(tasks)
    df = pd.DataFrame({
        "model": model, "split": split,
        "unique_id": np.repeat(tasks.unique_id.to_numpy(), H),
        "origin": np.repeat(tasks.origin.to_numpy(), H),
        "horizon": np.tile(np.arange(1, H + 1), n),
        "y": y.ravel(), "median": q[:, :, 11].ravel(),
        "wis": wis(q, y).ravel(),
        "cov50": coverage(q, y, 0.5).ravel(), "cov95": coverage(q, y, 0.95).ravel(),
        "bias": bias(q, y).ravel(),
        "ae": np.abs(q[:, :, 11] - y).ravel(),
        "scored": ok.ravel(),
        "nwis_ok": (y >= NWIS_MIN_FRAC * rowmax[:, None]).ravel(),
    })
    df["nwis"] = (df.wis + NWIS_EPS) / (df.y + NWIS_EPS)
    return df[df.scored].drop(columns="scored")


def save_forecasts(model: str, split: str, tasks: pd.DataFrame, q: np.ndarray, outbreaks) -> pd.DataFrame:
    mo = OUT / "model-output" / model
    sc = OUT / "scores"
    mo.mkdir(parents=True, exist_ok=True)
    sc.mkdir(parents=True, exist_ok=True)
    n = len(tasks)
    hub = to_hubverse(model, np.repeat(tasks.unique_id.to_numpy(), H),
                      np.repeat(tasks.reference_date.to_numpy(), H), np.tile(np.arange(1, H + 1), n),
                      q.reshape(n * H, -1))
    hub.to_parquet(mo / f"{split}.parquet", index=False)
    s = score_frame(model, split, tasks, q, outbreaks)
    s.to_parquet(sc / f"{model}__{split}.parquet", index=False)
    return s
