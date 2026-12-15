"""Calibrate wave width and frequency by indirect inference through the segmenter.

    python -m respiratory.synthetic.calibrate     # after fit; adds a 'calibration' entry per pathogen to dynamics.json

The log R_t regression in `fit` is run on smoothed series, which flattens peaks and attenuates both the
density-dependence coefficient beta and the shocks, so uncalibrated synthetic waves are too broad (median
segmented duration 24-31 weeks against 17-21 real). For each pathogen we choose a multiplier of beta and a
multiplier of the shock sds on a grid, so that state-level synthetic series, segmented with the same
prominence segmenter, match the real state-level outbreaks of the fitting seasons (2022-23 and 2023-24) in
median core duration and in outbreaks per series and season. Loss: squared log ratios of the two statistics.
4 worlds per grid point, fixed seeds. Only pre-test data are used.
"""
from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd

from .common import PATHOGENS, pathogen
from .fit import PARAMS
from .world import Params, simulate_series

BETA_GRID = (1.0, 2.0, 4.0, 8.0, 16.0)
SD_GRID = (0.75, 1.0, 1.5, 2.0, 3.0)
N_WORLDS = 4
FIT_SEASONS = ("2022-23", "2023-24")
CALENDAR = pd.date_range("2020-07-04", "2024-06-29", freq="7D")


def real_targets() -> dict:
    from ..baselines.data import load_meta
    m = load_meta()
    m = m[(m.geo_level == "state") & m.season.isin(FIT_SEASONS)]
    m = m.assign(p=m.disease.map(pathogen))
    out = {}
    for p, g in m.groupby("p"):
        out[p] = {"duration": float(g.duration.median()),
                  "rate": float(len(g) / g.series_id.nunique() / len(FIT_SEASONS))}
    return out


def synthetic_stats(params: Params, p: str) -> dict:
    from .generate import segment_rows
    tpl = params.series[(params.series.geo_level == "state") & (params.series.disease.map(pathogen) == p)]
    rows, n_series = [], 0
    for s in range(N_WORLDS):
        syn = simulate_series(params, tpl, CALENDAR, 5000 + s, f"CAL{s}", pathogens=(p,))
        r, meta = segment_rows(syn, 1, FIT_SEASONS)
        rows.append(r)
        n_series += syn.series_id.nunique()
    r = pd.concat(rows)
    return {"duration": float(r.duration.median()) if len(r) else 0.0,
            "rate": len(r) / n_series / len(FIT_SEASONS)}


def main() -> None:
    params = Params.load("holdout")
    target = real_targets()
    dyn = json.loads((PARAMS / "dynamics.json").read_text())
    for p in PATHOGENS:
        res = []
        for bs, ss in itertools.product(BETA_GRID, SD_GRID):
            params.dynamics[p]["calibration"] = {"beta_scale": bs, "sd_scale": ss}
            st = synthetic_stats(params, p)
            loss = np.log(max(st["duration"], 1) / target[p]["duration"]) ** 2 + \
                np.log(max(st["rate"], 1e-3) / target[p]["rate"]) ** 2
            res.append({"beta_scale": bs, "sd_scale": ss, **st, "loss": float(loss)})
        res = pd.DataFrame(res).sort_values("loss")
        best = res.iloc[0]
        dyn[p]["calibration"] = {"beta_scale": float(best.beta_scale), "sd_scale": float(best.sd_scale),
                                 "target": target[p], "achieved": {"duration": float(best.duration),
                                                                   "rate": float(best.rate)},
                                 "grid": res.round(4).to_dict("records")}
        print(p, target[p], "\n", res.head(5).round(3).to_string(index=False), flush=True)
    (PARAMS / "dynamics.json").write_text(json.dumps(dyn, indent=1))


if __name__ == "__main__":
    main()
