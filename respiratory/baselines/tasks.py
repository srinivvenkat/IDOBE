"""Forecast tasks: one per (outbreak, origin u), with the observed history values[0..u]."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import H, Outbreak


def make_tasks(outbreaks: dict[int, Outbreak], uids) -> pd.DataFrame:
    rows = []
    for uid in uids:
        ob = outbreaks[uid]
        for u in ob.origins(H):
            rows.append((uid, u, ob.dates[u]))
    return pd.DataFrame(rows, columns=["unique_id", "origin", "reference_date"])


def histories(outbreaks, tasks: pd.DataFrame) -> list[np.ndarray]:
    return [outbreaks[uid].values[: u + 1] for uid, u in zip(tasks.unique_id, tasks.origin)]


def truth(outbreaks, tasks: pd.DataFrame):
    """(n, H) observed targets and (n, H) mask of targets that are scored (not interpolated)."""
    y = np.stack([outbreaks[uid].values[u + 1: u + 1 + H] for uid, u in zip(tasks.unique_id, tasks.origin)])
    ok = ~np.stack([outbreaks[uid].imputed[u + 1: u + 1 + H] for uid, u in zip(tasks.unique_id, tasks.origin)])
    return y, ok
