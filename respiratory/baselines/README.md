# Respiratory IDOBE baselines

Forecasting baselines for the respiratory IDOBE benchmark (`respiratory/data/`), following the protocol in
`writeup/main_TR.tex` ("Benchmark splits", "Baseline methods", "Forecast Evaluation Metrics").

## Run (from the repository root)

```
pip install statsforecast neuralforecast optuna chronos-forecasting pyarrow
python -m respiratory.baselines.run_local                        # persistence, ARIMA, ETS, Rt-renewal
python -m respiratory.baselines.run_chronos                      # Chronos-2 zero-shot (downloads amazon/chronos-2)
python -m respiratory.baselines.run_global tune                  # Optuna on the 2023-24 validation season
python -m respiratory.baselines.run_global run --splits temporal random xpath-COVID-19 xpath-INFLUENZA xpath-RSV
python -m respiratory.baselines.run_global spatial --models NHITS TFT
python -m respiratory.baselines.run_fullseason --models persistence ets renewal NHITS Chronos2
python -m respiratory.baselines.evaluate                         # results/*.csv and writeup/tables/results_*.tex
python -m pytest respiratory/baselines/tests
```

All of it runs on CPU (4 cores: about 2.5 hours end to end).

## Protocol in brief

- **Scored set**: a fixed stratified sample of the 2024-25 and 2025-26 hold-out, at most 60 outbreaks per
  (pathogen, source, spatial level) stratum (846 outbreaks, 17,204 origins). Origins run from week 7 of the row
  to `len - 1 - 4`; interpolated weeks are not scored.
- **Splits** (`data.py`): temporal (train to 2022-23, validate 2023-24), random (v1-style, same size, drawn from
  all non-scored outbreaks), cross-pathogen `xpath-<P>` (ILI counts as influenza).
- **Scores** (`scoring.py`, `evaluate.py`): standard WIS (Bracher et al.) over 23 quantiles, relative WIS against
  persistence with strata weighted equally, NWIS for targets at least 10% of the outbreak peak, 50%/95% coverage,
  bias, and 1,000 bootstrap draws of outbreaks within strata.
- **Output**: hubverse-style model output in `output/model-output/<model>/<split>.parquet` (`unique_id` in place of
  `location`, `reference_date`, `horizon`, `target_end_date`, `output_type = quantile`) and per-target scores in
  `output/scores/` (both git-ignored; regenerate with the commands above). Tuned hyperparameters are in
  `output/tuning/`, summary tables in `results/`.

## Note on the v1 scoring code

The v1 baselines (`baselines/`) set `alpha = hi_q - lo_q`, which is the interval's coverage rather than alpha,
omitted the alpha/2 interval weights and divided by K + 1; several neural notebooks report only the absolute error
of the median as WIS. Scores here are not comparable with the v1 tables.
