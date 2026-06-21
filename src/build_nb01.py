import sys
sys.path.insert(0, "/home/claude/iot-sensor-prediction/src")
from nb_builder import build_notebook

cells = []

cells.append(("markdown", """\
# 01 — Data Cleaning: UCI Air Quality Sensor Dataset

**Industrial context.** This dataset comes from a field-deployed Air Quality Chemical
Multisensor Device situated at road level in a heavily polluted Italian city, recording
hourly averages from **March 2004 to February 2005**. The device hosts 5 metal-oxide
chemical sensors (tin oxide, titania, tungsten oxide ×2, indium oxide) alongside a
co-located certified reference analyzer. This mirrors a real industrial IoT scenario:
a permanently deployed sensor array reporting back over a long horizon, subject to drift,
cross-sensitivity between gases, dropouts, and occasional hardware faults — exactly the
kind of noisy real-world signal a fleet of field sensors (precision agriculture,
environmental monitoring, smart-city infrastructure) would produce.

**Target variable.** We forecast `CO(GT)` — the certified reference carbon monoxide
concentration (mg/m³) — using the array's own raw sensor responses (which do **not**
report true concentration, only an uncalibrated proportional response) plus weather
covariates (temperature, relative humidity, absolute humidity). This is the realistic
IoT framing: cheap on-device sensors approximating an expensive reference instrument.
We also forecast `NOx(GT)` and `NO2(GT)` as secondary targets to demonstrate the
pipeline generalizes (see notebook 03).

**Why this dataset for the "noisy IoT" brief.** Unlike many cleaned benchmark datasets,
this one has *real*, undisclosed sensor faults: a long, unbroken stretch of missing data
in `NMHC(GT)`, scattered single-hour dropouts across other channels, and known sensor
drift from cross-sensitivity (documented in De Vito et al., 2008, the dataset's source
paper). We don't have to synthesize noise to demonstrate cleaning skills — it's already
there.
"""))

cells.append(("code", """\
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

pd.set_option("display.max_columns", 20)
plt.rcParams["figure.figsize"] = (12, 4)

RAW_PATH = "../data/raw/AirQualityUCI.csv"
PROCESSED_PATH = "../data/processed/air_quality_clean.csv"
"""))

cells.append(("markdown", "## 1. Load & inspect raw data"))

cells.append(("code", """\
# The original UCI export uses ';' as a separator and ',' as the decimal point
# (European CSV convention), plus two trailing empty columns from a stray
# delimiter in the source export. We drop those explicitly rather than relying
# on pandas to silently coerce them.
df = pd.read_csv(RAW_PATH, sep=";", decimal=",")
print("Raw shape:", df.shape)
df.head()
"""))

cells.append(("code", """\
# Drop the two fully-empty trailing columns and any fully-empty trailing rows
# (a known artifact of this specific export — the file ends with several
# blank rows of just delimiters).
df = df.drop(columns=[c for c in df.columns if "Unnamed" in c])
df = df.dropna(how="all")
print("After dropping empty artifact rows/cols:", df.shape)
df.tail()
"""))

cells.append(("markdown", """\
## 2. Build a proper timestamp index

IoT data engineering note: raw exports give us `Date` and `Time` as separate string
columns. The very first data-engineering step for any time-series pipeline is
constructing a single, monotonic `DatetimeIndex` — everything downstream (resampling,
gap detection, lag features, train/test splitting) depends on this being correct.
"""))

cells.append(("code", """\
df["timestamp"] = pd.to_datetime(
    df["Date"] + " " + df["Time"].str.replace(".", ":", regex=False),
    format="%d/%m/%Y %H:%M:%S",
)
df = df.drop(columns=["Date", "Time"]).set_index("timestamp").sort_index()
print(df.index.min(), "→", df.index.max())
print("Duplicate timestamps:", df.index.duplicated().sum())
df.head()
"""))

cells.append(("markdown", """\
## 3. Detect missing timestamps (gaps in the hourly cadence)

The device is supposed to report once per hour. We reindex against a complete hourly
range and see where rows are entirely absent — this is distinct from "sensor reported
but value was invalid" (handled next); this is "sensor didn't report at all".
"""))

cells.append(("code", """\
full_range = pd.date_range(df.index.min(), df.index.max(), freq="h")
missing_timestamps = full_range.difference(df.index)
print(f"Expected hourly readings: {len(full_range)}")
print(f"Actual readings present:  {len(df)}")
print(f"Missing timestamps (sensor silent): {len(missing_timestamps)} "
      f"({len(missing_timestamps)/len(full_range):.1%})")

df = df.reindex(full_range)
df.index.name = "timestamp"
"""))

cells.append(("markdown", """\
## 4. Handle the `-200` sentinel (the dataset's "missing value" code)

This sensor array's logging firmware uses **`-200` as an explicit missing-value sentinel**
across every channel — a very common pattern in real industrial telemetry (rather than a
proper `NaN`, the hardware writes an out-of-range constant). Left as-is, `-200` would
silently corrupt any statistic or model trained on it (e.g. it would drag down a mean CO
reading enormously). We convert every `-200` to a true `NaN` first, **before** any
spike-detection step, so spike detection isn't confused by these sentinels.
"""))

cells.append(("code", """\
sentinel_counts = (df == -200).sum()
print("'-200' sentinel occurrences per column:")
print(sentinel_counts[sentinel_counts > 0].sort_values(ascending=False))
"""))

cells.append(("code", """\
df = df.replace(-200, np.nan)

missing_pct = df.isna().mean().sort_values(ascending=False) * 100
print("Missing % per column (sentinel + timestamp gaps combined):")
print(missing_pct.round(1))
"""))

cells.append(("markdown", """\
**Observation.** `NMHC(GT)` is missing for the overwhelming majority of the year — this
matches the documented dataset issue where that particular reference channel failed for
most of the deployment. In a real industrial setting, this is exactly the judgment call
an IoT engineer has to make: a sensor channel that's mostly dead isn't worth imputing
(imputing >90% of a column manufactures a signal that isn't real) — we **drop it** from
modeling entirely and note it in documentation, rather than pretending it's usable.
"""))

cells.append(("code", """\
DROP_COLS = ["NMHC(GT)"]  # >90% missing — not viable to impute meaningfully
df = df.drop(columns=DROP_COLS)
print(f"Dropped {DROP_COLS} due to near-total channel failure.")
df.isna().mean().sort_values(ascending=False).round(3) * 100
"""))

cells.append(("markdown", """\
## 5. Visualize missingness pattern over time

Before deciding *how* to fill gaps, we need to see *how* they're distributed: scattered
single-hour dropouts (typical of transient hardware/network glitches) behave very
differently from long contiguous outages (typical of a sensor power cycle or
maintenance window), and they call for different imputation strategies.
"""))

cells.append(("code", """\
fig, ax = plt.subplots(figsize=(14, 4))
missing_mask = df["CO(GT)"].isna().astype(int)
ax.fill_between(df.index, missing_mask, step="mid", color="crimson", alpha=0.6)
ax.set_title("CO(GT) missing-value pattern over the deployment year")
ax.set_ylabel("Missing (1) / Present (0)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
plt.tight_layout()
plt.savefig("../figures/01_missingness_pattern.png", dpi=120)
plt.show()

# Quantify gap-run lengths to decide on an interpolation cutoff
is_missing = df["CO(GT)"].isna()
gap_id = (is_missing != is_missing.shift()).cumsum()
gap_lengths = is_missing.groupby(gap_id).sum()
gap_lengths = gap_lengths[gap_lengths > 0]
print(gap_lengths.describe())
print("\\nLongest gaps (hours):", sorted(gap_lengths.values)[-10:])
"""))

cells.append(("markdown", """\
## 6. Out-of-bounds spike detection

Real sensor hardware occasionally emits physically implausible spikes (a brief voltage
glitch, an electromagnetic interference event, a momentary calibration fault) that are
*technically* present (not `NaN`) but obviously wrong. We use a **rolling median +
Median Absolute Deviation (MAD)** approach rather than a simple z-score, because MAD is
robust to the very outliers we're trying to detect (a z-score's own mean/std get dragged
around by the spikes themselves, weakening detection).
"""))

cells.append(("code", """\
def flag_spikes(series, window=24, n_mad=5):
    \"\"\"Flag points that deviate from a rolling median by more than `n_mad`
    robust standard deviations (1.4826 * MAD), a standard robust outlier rule
    for noisy sensor streams.\"\"\"
    rolling_median = series.rolling(window, center=True, min_periods=window // 2).median()
    abs_dev = (series - rolling_median).abs()
    mad = abs_dev.rolling(window, center=True, min_periods=window // 2).median()
    robust_std = 1.4826 * mad
    # Avoid division by zero on flat stretches
    robust_std = robust_std.replace(0, np.nan)
    z = abs_dev / robust_std
    return z > n_mad


SENSOR_COLS = [c for c in df.columns if df[c].dtype != "object"]
spike_report = {}
for col in SENSOR_COLS:
    spikes = flag_spikes(df[col])
    spike_report[col] = int(spikes.sum())
    df.loc[spikes, col] = np.nan  # treat confirmed spikes as missing, to be interpolated

print("Spikes detected & nulled per column:")
for k, v in sorted(spike_report.items(), key=lambda x: -x[1]):
    print(f"  {k:15s} {v}")
"""))

cells.append(("markdown", """\
## 7. Impute remaining gaps

Strategy, chosen deliberately by gap length:

- **Short gaps (≤ 3 hours):** linear time-interpolation. Physically justified — pollutant
  concentration and weather variables change smoothly hour-to-hour, so linear
  interpolation across a 1–3 hour outage is a reasonable estimate.
- **Longer gaps:** filled using the same hour-of-day & day-of-week's historical median
  (a simple seasonal-naive fill), since long outages shouldn't be linearly bridged
  (that would create unrealistic straight-line trends across many hours) but pollutant
  levels still follow strong diurnal/weekly cycles we can exploit.
"""))

cells.append(("code", """\
def seasonal_naive_fill(series, index):
    hour = index.hour
    dow = index.dayofweek
    lookup = series.groupby([hour, dow]).transform("median")
    return series.fillna(lookup)


for col in SENSOR_COLS:
    s = df[col]
    # Step 1: short-gap linear interpolation
    s = s.interpolate(method="time", limit=3, limit_direction="both")
    # Step 2: remaining long gaps -> seasonal (hour-of-day, day-of-week) median
    if s.isna().any():
        seasonal_fill = pd.Series(
            seasonal_naive_fill(s, df.index).values, index=df.index
        )
        s = s.fillna(seasonal_fill)
    # Step 3: any tiny residual (e.g. edge-of-dataset) -> global median, last resort
    s = s.fillna(s.median())
    df[col] = s

print("Remaining missing values after imputation:", df[SENSOR_COLS].isna().sum().sum())
"""))

cells.append(("markdown", "## 8. Before/after comparison plot"))

cells.append(("code", """\
fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
window_start, window_end = "2004-08-01", "2004-09-15"

raw_unclean = pd.read_csv(RAW_PATH, sep=";", decimal=",")
raw_unclean = raw_unclean.drop(columns=[c for c in raw_unclean.columns if "Unnamed" in c]).dropna(how="all")
raw_unclean["timestamp"] = pd.to_datetime(
    raw_unclean["Date"] + " " + raw_unclean["Time"].str.replace(".", ":", regex=False),
    format="%d/%m/%Y %H:%M:%S",
)
raw_unclean = raw_unclean.set_index("timestamp").sort_index().replace(-200, np.nan)

axes[0].plot(raw_unclean.loc[window_start:window_end, "CO(GT)"], color="crimson", lw=0.8)
axes[0].set_title("CO(GT) — raw (sentinel-nulled, uncleaned)")
axes[1].plot(df.loc[window_start:window_end, "CO(GT)"], color="seagreen", lw=0.8)
axes[1].set_title("CO(GT) — after gap-fill, dropout handling & spike removal")
plt.tight_layout()
plt.savefig("../figures/01_before_after_cleaning.png", dpi=120)
plt.show()
"""))

cells.append(("markdown", "## 9. Save cleaned dataset"))

cells.append(("code", """\
df.to_csv(PROCESSED_PATH)
print(f"Saved cleaned dataset to {PROCESSED_PATH} — shape {df.shape}")
df.describe().T
"""))

build_notebook(cells, "/home/claude/iot-sensor-prediction/notebooks/01_data_cleaning.ipynb")
print("Build script complete")
