"""Build the LaTeX tables in writeup/tables/ from the respiratory IDOBE data.

Run from the repository root:  python writeup/scripts/make_tables.py
Reads respiratory/data/ and segmentation/results/, writes writeup/tables/*.tex.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "respiratory" / "data"
OUT = ROOT / "writeup" / "tables"

SOURCE = {"JHU_CSSE": "JHU CSSE", "NHSN": "NHSN", "NSSP": "NSSP",
          "RESP_NET": "RESP-NET", "ILINET": "ILINet"}
EVENT = {"CASES": "cases", "DEATHS": "deaths", "HOSPITALIZATIONS": "hosp. admissions",
         "HOSPITALIZATION_RATE": "hosp. rate (/100k)", "PERCENT_ED_VISITS": "\\% ED visits",
         "PERCENT_UNWEIGHTED": "\\% ILI (unweighted)", "PERCENT_WEIGHTED": "\\% ILI (weighted)"}
LEVELS = ["national", "hhs_region", "state", "hsa", "county"]
LEVEL_NAME = {"national": "Nat.", "hhs_region": "HHS", "state": "State", "hsa": "HSA", "county": "County"}
DISEASE_NAME = {"COVID-19": "COVID-19", "INFLUENZA": "Influenza", "ILI": "ILI", "RSV": "RSV"}


def fmt(n):
    return f"{int(n):,}"


def load():
    o = pd.read_csv(DATA / "outbreaks_respiratory.csv", usecols=range(8))
    m = pd.read_csv(DATA / "outbreaks_respiratory_meta.csv", low_memory=False)
    s = pd.read_csv(DATA / "series_index.csv", low_memory=False)
    return o.merge(m, on="unique_id"), s


def outbreak_table(df, series):
    sid_col = "series_id"
    g = df.groupby(["disease", "event", "source"])
    rows = []
    for (d, e, src), x in g:
        ser = series[(series.disease == d) & (series.event == e) & (series.source == src)] \
            if {"disease", "event", "source"} <= set(series.columns) else None
        n_series = len(ser) if ser is not None else x[sid_col].nunique()
        levels = ", ".join(LEVEL_NAME[l] for l in LEVELS if (x.geo_level == l).any())
        rows.append((DISEASE_NAME[d], EVENT[e], SOURCE[src], levels, fmt(n_series), fmt(len(x)),
                     fmt((x.geo_level == "county").sum() + (x.geo_level == "hsa").sum()),
                     pd.to_datetime(x.core_start_date).min().strftime("%Y-%m"),
                     pd.to_datetime(x.core_end_date).max().strftime("%Y-%m"),
                     f"{x.duration.median():.0f}", fmt(x.holdout.sum())))
    lines = [r"\begin{tabular}{lllllrrrllrr}", r"\toprule",
             r"Disease & Outcome & Source & Levels & Series & Outbreaks & Sub-state & First onset & Last end & Med.\ dur. & Hold-out \\",
             r"\midrule"]
    prev = None
    for r in rows:
        if prev is not None and r[0] != prev:
            lines.append(r"\midrule")
        prev = r[0]
        lines.append(" & ".join(r) + r" \\")
    lines += [r"\midrule",
              f"Total & & & & {fmt(df[sid_col].nunique())} & {fmt(len(df))} & "
              f"{fmt(df.geo_level.isin(['county','hsa']).sum())} & & & {df.duration.median():.0f} & {fmt(df.holdout.sum())} \\\\",
              r"\bottomrule", r"\end{tabular}"]
    (OUT / "outbreaks_data_table.tex").write_text("\n".join(lines) + "\n")


def level_table(df):
    t = pd.crosstab(df.source, df.geo_level).reindex(columns=LEVELS, fill_value=0)
    lines = [r"\begin{tabular}{l" + "r" * (len(LEVELS) + 1) + "}", r"\toprule",
             "Source & " + " & ".join(LEVEL_NAME[l] for l in LEVELS) + r" & Total \\", r"\midrule"]
    for src in ["ILINET", "NHSN", "RESP_NET", "NSSP", "JHU_CSSE"]:
        r = t.loc[src]
        lines.append(SOURCE[src] + " & " + " & ".join(fmt(v) if v else "--" for v in r) + f" & {fmt(r.sum())}" + r" \\")
    tot = t.sum()
    lines += [r"\midrule", "Total & " + " & ".join(fmt(v) for v in tot) + f" & {fmt(tot.sum())}" + r" \\",
              r"\bottomrule", r"\end{tabular}"]
    (OUT / "outbreaks_by_level.tex").write_text("\n".join(lines) + "\n")


def segmentation_table():
    r = pd.read_csv(ROOT / "segmentation" / "results" / "synthetic_comparison.csv")
    lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Peak level & Method & Recall & Precision & Detected/true & Peak error (d) \\", r"\midrule"]
    prev = None
    for _, x in r.iterrows():
        if prev is not None and x.level != prev:
            lines.append(r"\midrule")
        lev = x.level.replace("~", r"$\sim$") if x.level != prev else ""
        prev = x.level
        meth = x.method.replace("prominence v0.1", "Prominence (ours)").replace("epidemicKabu", "EpidemicKabu")
        lines.append(f"{lev} & {meth} & {x.recall:.3f} & {x.precision:.3f} & "
                     f"{x.predicted/x.true:.2f} & {x.mean_peak_error_days:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "segmentation_validation.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    df, series = load()
    outbreak_table(df, series)
    level_table(df)
    segmentation_table()
    print("wrote", sorted(p.name for p in OUT.glob("*.tex")))
