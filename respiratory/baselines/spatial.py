"""Covariates for the spatio-temporal track (state-level targets).

For a state-level outbreak of source S and pathogen P in state f, six aligned weekly series over the
outbreak row's weeks are used as past-only (historical) exogenous inputs:

* ``parent``: the HHS region (NHSN, ILINET) or the national series (NSSP, RESP-NET) of the same source,
  pathogen and outcome;
* ``child``: the mean of the state's HSA series (NSSP only);
* ``x_NHSN``, ``x_NSSP``, ``x_RESP_NET``, ``x_ILINET``: the same pathogen in the same state from the other
  sources (ILI is paired with influenza; the target's own source slot is left empty).

Each covariate is put on the target-independent scale log1p(x / s), where s is its mean over the first 8
weeks of the row (always before the first forecast origin, so no future values are used), and a 0/1
availability mask is added per slot: 12 inputs in all. Missing values are 0 with mask 0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import DATA, MIN_ORIGIN

SLOTS = ["parent", "child", "x_NHSN", "x_NSSP", "x_RESP_NET", "x_ILINET"]
EXOG_NAMES = SLOTS + [f"{s}_avail" for s in SLOTS]

HHS = {1: "09 23 25 33 44 50", 2: "34 36 72 78", 3: "10 11 24 42 51 54", 4: "01 12 13 21 28 37 45 47",
       5: "17 18 26 27 39 55", 6: "05 22 35 40 48", 7: "19 20 29 31", 8: "08 30 38 46 49 56",
       9: "04 06 15 32 60 66 69", 10: "02 16 41 53"}
STATE_HHS = {f: f"HHS{r}" for r, fs in HHS.items() for f in fs.split()}
EVENT = {"NHSN": "HOSPITALIZATIONS", "NSSP": "PERCENT_ED_VISITS", "RESP_NET": "HOSPITALIZATION_RATE",
         "ILINET": "PERCENT_UNWEIGHTED"}


def _disease_for(source: str, pathogen: str) -> str | None:
    if source == "ILINET":
        return "ILI" if pathogen == "INFLUENZA" else None
    return pathogen


class CovariateBank:
    def __init__(self):
        s = pd.read_csv(DATA / "series_long.csv.gz", dtype={"location_fips": str}, parse_dates=["date"],
                        usecols=["source", "disease", "event", "geo_level", "location_fips", "date", "value"])
        s = s[s.source.isin(EVENT) & (s.event == s.source.map(EVENT))]
        s["state"] = np.where(s.geo_level == "hsa", s.location_fips.str[3:5], s.location_fips)
        self.series = {k: g.set_index("date")["value"].sort_index()
                       for k, g in s[s.geo_level != "hsa"].groupby(["source", "disease", "geo_level", "location_fips"])}
        hsa = s[(s.geo_level == "hsa")]
        self.child = {k: g.groupby("date")["value"].mean().sort_index()
                      for k, g in hsa.groupby(["disease", "state"])}

    def _get(self, key):
        return self.series.get(key)

    def covariates(self, ob) -> np.ndarray:
        """(len(row), 12) covariate matrix for a state-level outbreak."""
        pathogen = "INFLUENZA" if ob.disease == "ILI" else ob.disease
        f = ob.location_fips
        cols = {}
        if ob.source in ("NHSN", "ILINET"):
            cols["parent"] = self._get((ob.source, ob.disease, "hhs_region", STATE_HHS.get(f, "")))
        else:
            cols["parent"] = self._get((ob.source, ob.disease, "national", "US"))
        cols["child"] = self.child.get((ob.disease, f)) if ob.source == "NSSP" else None
        for src in ("NHSN", "NSSP", "RESP_NET", "ILINET"):
            d = _disease_for(src, pathogen)
            cols[f"x_{src}"] = None if (src == ob.source or d is None) else self._get((src, d, "state", f))
        n = len(ob.values)
        out = np.zeros((n, 2 * len(SLOTS)))
        for j, slot in enumerate(SLOTS):
            ser = cols.get(slot)
            if ser is None:
                continue
            x = ser.reindex(ob.dates).to_numpy(dtype=float)
            head = x[: MIN_ORIGIN + 1]
            base = head[np.isfinite(head)].mean() if np.isfinite(head).any() else np.nan
            if not np.isfinite(base) or base <= 0:
                continue
            ok = np.isfinite(x)
            out[ok, j] = np.log1p(np.clip(x[ok], 0, None) / base)
            out[ok, len(SLOTS) + j] = 1.0
        return out
