"""LaTeX tables for the writeup from the validation and ranking outputs.

    python -m respiratory.synthetic.tables    # -> writeup/tables/synthetic_validation.tex, synthetic_rankings.tex
"""
from __future__ import annotations

import json

import pandas as pd

from .common import OUT
from .rankings import RESULTS

TABLES = OUT.parents[2] / "writeup" / "tables"
COLS = [("null, real B", "Real B"), ("null, real 2022-24", "Real 2022--24"), ("renewal (in-dist)", "Renewal"),
        ("renewal (stress)", "Renewal, stress"), ("fpca+", "FPCA+")]
NAMES = {"persistence": "Persistence", "arima": "ARIMA", "ets": "ETS", "renewal": "$R_t$ renewal",
         "Chronos2": "Chronos-2", "MLP": "MLP", "NHITS": "N-HiTS", "TFT": "TFT"}


def _fmt(x):
    return "--" if pd.isna(x) else f"{x:.2f}"


def validation():
    rep = pd.read_csv(OUT / "validation" / "by_stratum.csv")
    s = json.loads((OUT / "validation" / "summary.json").read_text())
    piv = rep.pivot_table(index="group", columns="sample", values="auc")
    n = rep.groupby("group").n_real_holdout.first()
    lines = [r"\begin{tabular}{lr" + "r" * len(COLS) + "}", r"\toprule",
             "Stratum & $n$ & " + " & ".join(c for _, c in COLS) + r" \\", r"\midrule"]
    for g in [x for x in piv.index if x != "small strata (pooled)"] + ["small strata (pooled)"]:
        label = g.replace("|", ", ").replace("_", r"\_") if "|" in g else "Small strata (pooled)"
        lines.append(f"{label} & {n[g]:,} & " + " & ".join(_fmt(piv.loc[g].get(k)) for k, _ in COLS) + r" \\")
    pooled = {r["sample"]: r for r in s["pooled"]}
    lines += [r"\midrule", "All strata, pooled & " + f"{int(n.sum()):,}" + " & " +
              " & ".join(_fmt(pooled[k]["auc"]) for k, _ in COLS) + r" \\",
              "All strata, pooled (7 shape statistics) & & " + " & ".join(_fmt(pooled[k]["auc_core"]) for k, _ in COLS)
              + r" \\", r"\bottomrule", r"\end{tabular}"]
    (TABLES / "synthetic_validation.tex").write_text("\n".join(lines) + "\n")


def rankings():
    w = pd.read_csv(RESULTS / "rel_wis_real_vs_synthetic.csv", index_col=0)
    tab = pd.read_csv(RESULTS / "synthetic_overall.csv")
    ag = pd.read_csv(RESULTS / "ranking_agreement.csv")
    ci = {(r["sample"], r["model"]): (r.rel_wis_lo, r.rel_wis_hi) for _, r in tab.iterrows()}
    real = pd.read_csv(OUT.parents[1] / "baselines" / "results" / "temporal_overall.csv").set_index("model")
    order = w.sort_values("real").index
    lines = [r"\begin{tabular}{lccc}", r"\toprule", r"Model & Real hold-out & Synthetic hold-out & Synthetic, stress \\",
             r"\midrule"]
    rank = {c: w[c].rank().astype(int) for c in w.columns}
    for m in order:
        cells = [f"{real.loc[m, 'rel_wis']:.2f} ({real.loc[m, 'rel_wis_lo']:.2f}--{real.loc[m, 'rel_wis_hi']:.2f}) [{rank['real'][m]}]"]
        for s in ["holdout", "stress"]:
            lo, hi = ci[(s, m)]
            cells.append(f"{w.loc[m, s]:.2f} ({lo:.2f}--{hi:.2f}) [{rank[s][m]}]")
        lines.append(f"{NAMES[m]} & " + " & ".join(cells) + r" \\")
    t = ag[ag.disease.isna()].set_index("sample")
    lines += [r"\midrule", r"Kendall's $\tau$ with the real order & & " +
              " & ".join(f"{t.loc[s, 'kendall_tau']:.2f} ({t.loc[s, 'tau_lo']:.2f}--{t.loc[s, 'tau_hi']:.2f})"
                         for s in ["holdout", "stress"]) + r" \\", r"\bottomrule", r"\end{tabular}"]
    (TABLES / "synthetic_rankings.tex").write_text("\n".join(lines) + "\n")


def main():
    validation()
    if (RESULTS / "rel_wis_real_vs_synthetic.csv").exists():
        rankings()


if __name__ == "__main__":
    main()
