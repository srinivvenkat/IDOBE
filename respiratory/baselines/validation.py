"""Validation sample (2023-24 season) and the tuning objective shared by the renewal grid and Optuna."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import score_frame
from .data import SEED, VAL_SEASON, load_outbreaks
from .local_models import persistence
from .tasks import histories, make_tasks

VAL_PER_STRATUM = 30


def val_sample(meta: pd.DataFrame, uids=None, per_stratum: int = VAL_PER_STRATUM, seed: int = SEED + 1):
    v = meta[meta.season == VAL_SEASON]
    if uids is not None:
        v = v[v.unique_id.isin(set(uids))]
    rng = np.random.default_rng(seed)
    parts = [g.iloc[np.sort(rng.choice(len(g), min(per_stratum, len(g)), replace=False))]
             for _, g in v.sort_values("unique_id").groupby("stratum")]
    return pd.concat(parts)


class Objective:
    """Geometric mean over strata of mean WIS relative to persistence on a validation sample."""

    def __init__(self, sample: pd.DataFrame):
        self.sample = sample
        self.outbreaks = load_outbreaks(sample.unique_id)
        self.tasks = make_tasks(self.outbreaks, sample.unique_id)
        self.hist = histories(self.outbreaks, self.tasks)
        self.info = sample.set_index("unique_id").loc[self.tasks.unique_id]
        base = score_frame("persistence", "val", self.tasks, persistence(self.hist), self.outbreaks)
        self.strata = sample.set_index("unique_id").stratum
        self.base = base.groupby(base.unique_id.map(self.strata)).wis.mean()

    def __call__(self, q: np.ndarray) -> float:
        s = score_frame("m", "val", self.tasks, q, self.outbreaks)
        rel = s.groupby(s.unique_id.map(self.strata)).wis.mean() / self.base
        return float(np.exp(np.log(rel).mean()))
