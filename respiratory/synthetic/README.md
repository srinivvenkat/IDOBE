# Synthetic respiratory outbreaks (renewal generator)

A semi-mechanistic generator for respiratory IDOBE. It simulates whole surveillance series from a latent
renewal epidemic, observes them through each real series' fitted noise model, and cuts outbreaks with the
same prominence segmenter as the real data, so synthetic rows have the schema and conventions of
`respiratory/data/outbreaks_respiratory.csv` (core outbreak plus 4 weeks of padding on each side).

Synthetic data serve two purposes: an extra hold-out sample that no model has seen, and extra training data.
The FPCA generator in `synthetic/` is kept as a comparison arm (`fpca.py`).

## Run (from the repository root)

```
python -m respiratory.synthetic.fit            # parameters from weeks before 2024-07-01 -> output/params/
python -m respiratory.synthetic.calibrate      # wave width and frequency through the segmenter
python -m respiratory.synthetic.generate holdout
python -m respiratory.synthetic.generate stress
python -m respiratory.synthetic.generate augment
python -m respiratory.synthetic.validate       # -> output/validation/
python -m respiratory.synthetic.rankings run   # baselines on the synthetic hold-out (CPU, ~40 min)
python -m respiratory.synthetic.rankings evaluate   # -> results/
python -m respiratory.synthetic.figures        # -> writeup/figs/synthetic_examples.png
python -m pytest respiratory/synthetic/tests
```

Fit, calibration and generation take about 3 minutes; everything is seeded.

## Model

**Latent epidemic.** For each pathogen (COVID-19, influenza, RSV) and state, weekly incidence follows the
renewal equation `I_t = R_t * sum_k w_k I_{t-k}` with the weekly generation intervals of the renewal baseline
(`respiratory/baselines/local_models.py`: COVID-19 3.5/2.4 days, influenza 3.6/1.6, RSV 7.5/2.1; lag 0 dropped).
`log R_t` follows

    log R_t = c0 + c1 cos(2 pi woy/52) + c2 sin(2 pi woy/52) + beta l_{t-1} + phi1 log R_{t-1} + phi2 log R_{t-2} + e_t

where `l` is log incidence. The coefficients are fitted by least squares to empirical `log R_t` of every
smoothed state-level series (NHSN, NSSP, RESP-NET, and JHU CSSE for COVID-19; not ILINet), after dropping
series whose residual sd is over 3 times the median (e.g. NHSN influenza in American Samoa). The shock `e_t`
has a national part shared by all states in a week and a state part, with sds from the residuals. Because
smoothing attenuates the shocks, `calibrate.py` rescales the density-dependence coefficient and the shock sds
on a grid so that synthetic state series, segmented like the real ones, match the real 2022-23/2023-24 state
outbreaks in median duration and outbreaks per series and season.

**Geography.** All series of one world that share a pathogen and state see the same latent curve. HHS-region
and national series see the burden-weighted sum of their states (weights: JHU CSSE cumulative cases). HSA
series (NSSP) see their state's curve times `exp(u_t)`, `u` an AR(1) fitted to the log ratio of real HSA and
state trends. County counts (JHU CSSE, augmentation sample only) are split from the synthetic state count by a
Dirichlet-multinomial with shares from the real county amplitudes, AR(1) share drift and a concentration fitted
by moments.

**Observation layer.** Each synthetic series copies a real *template* series: its location, source and fitted
observation parameters. The latent curve, lagged by the stream's delay (deaths 3 weeks, admissions and
RESP-NET 1 week), is mapped by a power law whose 5th and 95th percentiles are the template trend's (so
troughs and peak heights match the template, with a log-normal jitter of sd 0.2). Counts are negative binomial
with the template's dispersion; percentages and rates are a scaled negative binomial count `a * NB(mu/a, k)`
(variance `a mu + mu^2/k`, `a` the inverse effective denominator), rounded to the source's precision (NSSP 2
decimals, RESP-NET 1).

## Samples

| sample | worlds | fitted on | calendar | what it is for |
|---|---|---|---|---|
| `holdout` | 12 (seeds 10000+) | 2022-23 and 2023-24 | 2022-07 to 2026-06, outbreaks peaking in 2024-25 and 2025-26 kept | in-distribution synthetic hold-out |
| `stress` | 12 (seeds 20000+) | same, then shifted | same | out-of-distribution hold-out: shock sds x1.5, noise x2, amplitude x0.5, seasonal phase sd 6 weeks |
| `augment` | 3 (seeds 30000+) | all pre-test weeks, dynamics per season | each template's own coverage up to 2024-06 | training augmentation; includes JHU CSSE counties |

Hold-out templates are the series that still report in the hold-out seasons (60 HSAs per pathogen and world).
`scored.csv` draws from each hold-out sample, per (disease, source, geo_level) stratum, as many outbreaks as the
real scored set has. Unique ids start at 900001 (holdout), 920001 (stress) and 940001 (augment). Nothing in the
generator reads data from the hold-out seasons.

## Files

- `output/params/`: `dynamics.json` (coefficients, shock sds, calibration grid), `series_holdout.csv` and
  `series_all.csv` (per-template observation parameters), `local.json` (HSA/county AR(1), Dirichlet-multinomial
  concentration, state weights).
- `output/<sample>/outbreaks.csv` and `outbreaks_meta.csv` (provenance: world, template series, season);
  `scored.csv` for the hold-out samples. The augmentation sample is git-ignored (35 MB); regenerate it.
- `output/validation/`: `by_stratum.csv`, `summary.json`.
- `results/`: relative WIS on the synthetic samples, ranking agreement with the real hold-out, augmentation.

## Validation and results

See `output/validation/summary.json` and `results/`; the paper draft (`writeup/main_TR.tex`, "Synthetic
outbreaks") summarises them. Known shortcomings: synthetic waves are close to symmetric (skewness about 0,
real influenza and RSV outbreaks are right-skewed) and influenza waves are a few weeks wider than real ones;
NHSN RSV templates are fitted on the voluntary-reporting season 2023-24, so synthetic NHSN RSV counts are far
below the 2024-25 and 2025-26 levels.
