"""Figure for the writeup: real state series next to synthetic series from the same templates.

    python -m respiratory.synthetic.figures      # -> writeup/figs/synthetic_examples.png
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .common import OUT, load_series  # noqa: E402
from .generate import HOLDOUT_CAL, holdout_templates  # noqa: E402
from .world import Params, simulate_series  # noqa: E402

TEMPLATES = ["NHSN|COVID-19|HOSPITALIZATIONS|state|06", "NHSN|INFLUENZA|HOSPITALIZATIONS|state|51",
             "NSSP|RSV|PERCENT_ED_VISITS|state|48"]
TITLES = ["COVID-19 admissions, California (NHSN)", "Influenza admissions, Virginia (NHSN)",
          "RSV, % of ED visits, Texas (NSSP)"]
REAL, SYN = "#1f4e79", "#d9822b"


def main() -> None:
    import numpy as np
    params = Params.load("holdout")
    tpl = params.series[params.series.series_id.isin(TEMPLATES)]
    syn = [simulate_series(params, tpl, HOLDOUT_CAL, 10_000 + w, f"W{w}") for w in range(2)]
    real = load_series(["series_id", "date", "value"])
    real = real[real.series_id.isin(TEMPLATES) & (real.date >= HOLDOUT_CAL[0])]
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 6.4), sharex=True)
    for ax, sid, title in zip(axes, TEMPLATES, TITLES):
        r = real[real.series_id == sid]
        ax.plot(r.date, r.value, color=REAL, lw=1.4, label="real")
        for k, s in enumerate(syn):
            g = s[s.template == sid]
            ax.plot(g.date, g.value, color=SYN, lw=1.0, alpha=1.0 if k == 0 else 0.45,
                    label="synthetic (two worlds)" if k == 0 else None)
        ax.axvspan(pd.Timestamp("2024-07-01"), HOLDOUT_CAL[-1], color="0.93", zorder=0)
        ax.set_title(title, fontsize=9, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    axes[-1].text(pd.Timestamp("2024-07-15"), axes[-1].get_ylim()[1] * 0.9, "hold-out seasons", fontsize=8,
                  color="0.4")
    fig.tight_layout()
    out = OUT.parents[2] / "writeup" / "figs" / "synthetic_examples.png"
    fig.savefig(out, dpi=200)
    print(out)


if __name__ == "__main__":
    main()
