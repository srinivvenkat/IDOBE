"""Shared constants and helpers for the synthetic generator."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..baselines.local_models import GENERATION_INTERVAL, weekly_gi
from ..segment import gaussian_smooth

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
DATA = ROOT.parent / "data"

PATHOGENS = ("COVID-19", "INFLUENZA", "RSV")
TEST_START = pd.Timestamp("2024-07-01")      # first day of the 2024-25 hold-out season
COUNT_EVENTS = {"CASES", "DEATHS", "HOSPITALIZATIONS"}
SMOOTH_SIGMA = 1.5                           # weeks, for trend / residual decomposition
# Reporting precision of each source: decimals (None = integers from a count model).
DECIMALS = {"NSSP": 2, "RESP_NET": 1, "ILINET": 6}
# Weeks by which each observation stream lags the latent infection curve.
LAG = {"JHU_CSSE|CASES": 0, "JHU_CSSE|DEATHS": 3, "NHSN|HOSPITALIZATIONS": 1,
       "RESP_NET|HOSPITALIZATION_RATE": 1, "NSSP|PERCENT_ED_VISITS": 0,
       "ILINET|PERCENT_UNWEIGHTED": 0, "ILINET|PERCENT_WEIGHTED": 0}

# HHS regions by state FIPS.
HHS = {1: "09 23 25 33 44 50", 2: "34 36 72 78", 3: "10 11 24 42 51 54", 4: "01 12 13 21 28 37 45 47",
       5: "17 18 26 27 39 55", 6: "05 22 35 40 48", 7: "19 20 29 31", 8: "08 30 38 46 49 56",
       9: "04 06 15 32 60 66 69", 10: "02 16 41 53"}
STATE_TO_HHS = {s: f"HHS{r}" for r, ss in HHS.items() for s in ss.split()}


def pathogen(disease: str) -> str:
    return "INFLUENZA" if disease == "ILI" else disease


def gi(p: str) -> np.ndarray:
    return weekly_gi(*GENERATION_INTERVAL[p])


def state_of(geo_level: str, fips: str) -> str | None:
    """State FIPS a sub-national series belongs to (NYC and 'NY excluding NYC' count as New York)."""
    if geo_level in ("state", "county"):
        return "36" if fips in ("NYC", "36-NYC") else fips[:2]
    if geo_level == "hsa":          # HSA ids look like HSA08-688
        return fips[3:5]
    return None


def smooth(y: np.ndarray) -> np.ndarray:
    return np.clip(gaussian_smooth(y, SMOOTH_SIGMA), 0, None)


def season_of(date) -> str:
    date = pd.Timestamp(date)
    y = date.year if date.month >= 7 else date.year - 1
    return f"{y}-{str(y + 1)[2:]}"


def load_series(columns=None) -> pd.DataFrame:
    return pd.read_csv(DATA / "series_long.csv.gz", usecols=columns, parse_dates=["date"],
                       dtype={"location_fips": str, "target": str})
