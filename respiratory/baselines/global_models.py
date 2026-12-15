"""Global track: neural models trained across outbreaks (NeuralForecast), applied at every origin of the
held-out outbreaks. Each training outbreak row is one series; windows are sampled from all of them.
Targets are scaled per window (robust scaler), so counts, rates and percentages can share a model.
"""
from __future__ import annotations

import logging
import os

import numpy as np
import pandas as pd

from .data import H
from .scoring import QUANTILES, tidy_quantiles

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import torch  # noqa: E402

torch.set_num_threads(int(os.environ.get("IDOBE_TORCH_THREADS", "4")))
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
logging.getLogger("lightning_fabric").setLevel(logging.ERROR)


def long_df(series: dict[str, np.ndarray], exog: dict[str, np.ndarray] | None = None, exog_names=()) -> pd.DataFrame:
    ids = np.repeat(list(series), [len(v) for v in series.values()])
    ds = np.concatenate([np.arange(len(v)) for v in series.values()])
    df = pd.DataFrame({"unique_id": ids, "ds": ds, "y": np.concatenate(list(series.values()))})
    if exog is not None:
        x = np.concatenate([exog[k] for k in series])
        for j, n in enumerate(exog_names):
            df[n] = x[:, j]
    return df


def build_model(name: str, params: dict, exog_names=(), seed: int = 1):
    from neuralforecast.losses.pytorch import MQLoss
    from neuralforecast.models import MLP, NHITS, TFT
    common = dict(h=H, input_size=params["input_size"], loss=MQLoss(quantiles=list(QUANTILES)),
                  scaler_type="robust", learning_rate=params["learning_rate"], batch_size=params["batch_size"],
                  max_steps=params.get("max_steps", 1000), start_padding_enabled=True, random_seed=seed,
                  hist_exog_list=list(exog_names) or None, enable_progress_bar=False,
                  enable_model_summary=False, logger=False, accelerator="cpu",
                  windows_batch_size=params.get("windows_batch_size", 256))
    if name == "MLP":
        return MLP(num_layers=2, hidden_size=params.get("hidden_size", 256), **common)
    if name == "NHITS":
        return NHITS(**common)
    if name == "TFT":
        return TFT(hidden_size=params.get("hidden_size", 64), **common)
    raise ValueError(name)


def fit(name, params, train: dict[str, np.ndarray], exog=None, exog_names=(), seed=1):
    from neuralforecast import NeuralForecast
    model = build_model(name, params, exog_names, seed)
    nf = NeuralForecast(models=[model], freq=1)
    nf.fit(df=long_df(train, exog, exog_names))
    return nf


def predict(nf, hist: list[np.ndarray], exog_hist: list[np.ndarray] | None = None, exog_names=(),
            chunk: int = 20000) -> np.ndarray:
    """Forecast every history (truncated outbreak) with a fitted model; returns (n, H, 23)."""
    out = np.empty((len(hist), H, len(QUANTILES)))
    name = repr(nf.models[0])
    for start in range(0, len(hist), chunk):
        part = hist[start:start + chunk]
        series = {f"t{start + i:07d}": x for i, x in enumerate(part)}
        ex = None
        if exog_hist is not None:
            ex = {f"t{start + i:07d}": e for i, e in enumerate(exog_hist[start:start + chunk])}
        fc = nf.predict(df=long_df(series, ex, exog_names)).sort_values(["unique_id", "ds"])
        cols = [c for c in fc.columns if c.startswith(name)]
        q = fc[_order(cols, name)].to_numpy().reshape(len(part), H, len(QUANTILES))
        out[start:start + len(part)] = q
    return tidy_quantiles(out)


def _order(cols, name):
    """Order NeuralForecast MQLoss output columns by quantile level."""
    def level(c):
        if c in (name, f"{name}-median"):
            return 0.5
        side, pct = c.split("-")[-2], float(c.split("-")[-1])
        a = 1 - pct / 100
        return a / 2 if side == "lo" else 1 - a / 2
    cols = [c for c in cols if c != name or f"{name}-median" not in cols]
    return sorted(cols, key=level)
