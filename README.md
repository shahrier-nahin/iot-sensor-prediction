# IoT Sensor Data Trend Prediction — Air Quality CO Forecasting

End-to-end ML pipeline that cleans noisy, real-world IoT sensor telemetry and forecasts
pollutant concentration 6 hours ahead, comparing a gradient-boosted tree model against
an LSTM sequence model.

## 1. Industrial context & target variable

The data comes from a **field-deployed Air Quality Chemical Multisensor Device**, installed
at road level in a heavily polluted Italian city and recording hourly averages from
**March 2004 to February 2005**. This is a genuine industrial IoT deployment: a permanently
installed array of 5 low-cost metal-oxide chemiresistor sensors (tin oxide, titania, two
tungsten oxide variants, indium oxide), each nominally targeting a different pollutant,
alongside a co-located certified reference analyzer used as ground truth. This setup —
cheap, drift-prone field sensors trying to approximate an expensive reference instrument —
is structurally identical to deployments in precision agriculture (cheap soil/moisture
sensors vs. lab-grade calibration), aquaculture monitoring, or any industrial telemetry
fleet where sensor cost and reliability are inversely related to accuracy.

**Target variable:** `CO(GT)` — the certified-reference carbon monoxide concentration
(mg/m³) — forecast **6 hours ahead** using the array's own raw, uncalibrated sensor
responses plus weather covariates (temperature, relative humidity, absolute humidity).
The pipeline also supports `NOx(GT)` and `NO2(GT)` as alternate targets by changing two
constants in notebook 02 (`TARGET`, and the column dropped from features if it's the
new target).

Dataset source: De Vito et al. (2008), *"On field calibration of an electronic nose for
benzene estimation in an urban pollution monitoring scenario"*, Sensors and Actuators B,
distributed via the UCI Machine Learning Repository (Air Quality Data Set).

## 2. Repository structure

```
notebooks/
  01_data_cleaning.ipynb       # raw load, timestamp construction, missing-value &
                                # spike handling, before/after visualization
  02_feature_engineering.ipynb # lag features, rolling stats, cyclical time encodings,
                                # chronological train/val/test split
  03_modeling.ipynb            # naive baseline, LightGBM, LSTM — training & early stopping
  04_evaluation.ipynb          # RMSE/MAE/R², ground-truth-vs-predicted plots,
                                # residual analysis
data/
  raw/AirQualityUCI.csv        # original UCI export (semicolon-delimited, EU decimals)
  processed/                   # cleaned data, train/val/test splits, predictions
models/                        # saved LightGBM (.pkl) and LSTM (.keras) artifacts
figures/                       # all generated plots, also embedded in the notebooks
requirements.txt
```

## 3. Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/01_data_cleaning.ipynb
```

Run notebooks in order (01 → 04); each writes intermediate artifacts to `data/processed/`
and `models/` that the next notebook reads.

## 4. Must-Explain: data-cleaning methodology & justification

The raw export has three distinct categories of "bad data," handled with different
techniques because they have different causes:

1. **Sentinel missing values (`-200`).** The device firmware writes `-200` instead of a
   proper null whenever a channel fails to report — a very common pattern in real
   industrial telemetry. Left unconverted, `-200` would catastrophically corrupt any
   mean/std calculation or model (it would look like a legitimate, enormous negative
   reading). We convert every `-200` to `NaN` immediately, before any other cleaning step.
   One channel (`NMHC(GT)`) is missing **90%** of the time — rather than impute the vast
   majority of a column (which manufactures signal that doesn't exist), we **drop it**
   entirely from modeling, a deliberate engineering judgment call documented in notebook 01.

2. **Out-of-bounds spikes.** Detected with a **rolling-median + Median Absolute Deviation
   (MAD)** rule rather than a simple z-score. MAD is robust to the very outliers being
   detected — a z-score's mean/std get dragged by the spikes themselves, weakening
   detection precisely when it matters most. Flagged spikes are nulled and folded into the
   same imputation step as missing values.

3. **Gap-filling strategy, chosen by gap length:**
   - **Short gaps (≤3 hours):** linear time-interpolation. Physically justified — pollutant
     concentration changes smoothly hour-to-hour, so a short linear bridge is a reasonable
     estimate.
   - **Longer gaps:** filled with the historical median for that specific (hour-of-day,
     day-of-week) combination — a seasonal-naive fill. Long outages shouldn't be linearly
     bridged (that manufactures an unrealistic straight-line trend across many hours), but
     pollutant levels follow strong diurnal/weekly cycles we can exploit instead.

The before/after visualization in notebook 01 (`figures/01_before_after_cleaning.png`)
shows the cleaned series preserves the realistic diurnal sawtooth pattern (morning/evening
traffic peaks) while closing every gap.

## 5. Must-Explain: feature engineering justification

- **Lag features** (`t-1, t-2, t-3, t-6, t-12, t-24`): CO concentration is strongly
  autocorrelated hour-to-hour; the 24h lag specifically captures "yesterday, same hour,"
  exploiting the strong daily traffic-driven cycle.
- **Rolling window statistics** (mean/std over 3h/6h/24h, computed strictly on *past* data
  via an explicit `.shift(1)` before windowing, to avoid leaking the current reading into
  its own statistic): smooths short-term sensor noise and captures local trend/volatility
  beyond what a single lag value reveals.
- **Cyclical time encodings** (`sin`/`cos` of hour-of-day, day-of-week, month): avoids the
  false discontinuity a raw integer encoding would create (hour 23 and hour 0 are adjacent
  in reality, but numerically far apart). The feature-importance plot in notebook 03
  (`figures/03_lgb_feature_importance.png`) confirms this was the right call —
  `hour_sin`/`hour_cos` are the single most predictive features, validating the strong
  diurnal pollution cycle this dataset is known for.
- **Cross-sensor features**: the array's raw chemiresistor responses and weather variables
  carry real signal for the reference CO reading because of genuine cross-sensitivity
  between co-located gas sensors and humidity/temperature effects on chemiresistor
  response — a well-documented property of this exact sensor hardware (De Vito et al.,
  2008).

**Chronological split (not random shuffle):** train on the earliest ~70%, validate on the
next ~15%, test on the final ~15%. A random shuffle split would leak future context into
training, since adjacent-hour rows share heavily overlapping lag/rolling features —
producing an artificially optimistic validation score that wouldn't hold in production,
where you only ever have the past to predict the future.

## 6. Must-Explain: model architecture & overfitting safeguards

Two model families were deliberately compared rather than committing to one upfront:

- **LightGBM** (gradient-boosted trees) on the full engineered feature table — strong,
  fast tabular baseline; handles non-linear feature interactions natively; trains in
  seconds; interpretable via feature importance. The realistic "production-first" choice
  for a lightweight IoT forecasting service.
- **LSTM** (2-layer, 32→16 units, with dropout) trained directly on the raw 24-hour
  windowed sensor sequence — tests whether learned temporal representations beat manual
  feature engineering.

**Overfitting safeguards specific to time series:**
- Strict chronological splitting (no shuffling) throughout.
- **Early stopping** on the validation set for both models — LightGBM via
  `early_stopping_rounds=50`, LSTM via a Keras `EarlyStopping` callback monitoring
  `val_loss` with `patience=10` and `restore_best_weights=True`.
- LightGBM: explicit regularization (`max_depth=6`, `min_child_samples=20`,
  L1/L2 penalties, subsampling) rather than letting trees grow unconstrained.
- LSTM: dropout (0.2) between recurrent layers and a deliberately small hidden size
  relative to the ~6,500 training rows available — a large LSTM would memorize rather
  than generalize on a dataset this size.
- A **naive persistence baseline** ("predict the last known value") is always reported
  alongside both models, so neither result is graded against a vacuum — both models must
  prove they beat doing nothing clever.

## 7. Results

| Model              | RMSE (mg/m³) | MAE (mg/m³) | R²     |
|---------------------|:-----------:|:-----------:|:------:|
| Naive persistence   | 1.7793      | 1.3513       | -0.837 |
| **LightGBM**        | **1.0262**  | **0.7884**   | **0.389** |
| LSTM                | 1.0474      | 0.8088       | 0.364  |

Both models cut RMSE by **~42%** relative to the naive baseline. LightGBM edges out the
LSTM slightly — a common, well-documented finding on small/medium tabular-style time
series: gradient-boosted trees on well-engineered lag/rolling features are often
competitive with or better than recurrent architectures unless there's substantially more
training data or longer-range dependencies than a 24-hour lookback captures. See
`figures/04_zoomed_window.png` and `figures/04_scatter_actual_vs_predicted.png` for the
visual comparison — both models track the general trend well but under-predict sharp,
short-lived pollution spikes, an expected limitation for 6h-ahead forecasting of
traffic-driven events that are inherently hard to anticipate that far in advance.

## 8. Limitations & possible extensions

- Sharp, short-duration spikes are under-predicted by both models — a quantile-regression
  or asymmetric loss objective would likely improve spike capture at the cost of
  average-case accuracy.
- Only one year of data is available, limiting the model's ability to learn year-over-year
  seasonal effects (e.g. winter heating season vs. summer).
- The LSTM architecture was kept deliberately small given the dataset size; a larger model
  with more training data (or transfer learning from a related sensor deployment) could
  plausibly close or reverse the gap with LightGBM.
