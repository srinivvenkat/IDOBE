"""Load the original FPCA generator and validation code in synthetic/ (a folder of scripts, not a package)."""
from __future__ import annotations

import importlib.util
import sys

from .common import ROOT

LEGACY = ROOT.parents[1] / "synthetic"


def _load(name: str):
    key = f"_idobe_synthetic_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, LEGACY / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[key] = mod
        spec.loader.exec_module(mod)
    return sys.modules[key]


def features():
    """synthetic/validate.py: per-curve features, KS against a real-vs-real null, C2ST."""
    return _load("validate")


def fpca():
    """synthetic/generator.py: the FPCA generator."""
    return _load("generator")
