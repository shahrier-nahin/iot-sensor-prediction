import sys
sys.path.insert(0, "/home/claude/iot-sensor-prediction/src")
from nb_builder import build_notebook

cells = []

cells.append(("markdown", """\
# 02 — Feature Engineering

This notebook turns the cleaned hourly sensor stream into a supervised learning table:
features known at time *t* used to predict CO concentration at time *t + horizon*.

**Forecasting task.** We predict `CO(GT)` **6 hours ahead** (`horizon = 6`) — a useful
lead time for an air-quality alert system (long enough to act on, short enough that the
signal hasn't fully decorrelated). The same feature pipeline generalizes to other
horizons or targets (`NOx(GT)`, `NO2(GT)`) by changing two constants.

**Why these specific features:**
- **Lag features** (`t-1, t-2, t-3, t-6, t-12, t-24`): pollutant concentration is
  strongly autocorrelated hour-to-hour, and the 24h lag captures yesterday's value at
  the same hour (strong daily seasonality from traffic patterns).
- **Rolling window statistics** (mean/std/min/max over 3h, 6h, 24h): smooths short-term
  noise and captures local trend/volatility, which is informative for forecasting
  beyond what a single lag value reveals.
- **Cyclical time encodings** (hour-of-day, day-of-week via sin/cos): pollutant levels
  follow strong rush-hour and weekday/weekend cycles; sin/cos encoding avoids the
  false discontinuity a raw integer (e.g. hour 23 vs hour 0) would create.
- **Cross-sensor features**: the array's own raw chemiresistor responses
  (`PT08.S1`...`PT08.S5`) plus weather (`T`, `RH`, `AH`) carry real predictive signal
  for the reference CO concentration, since CO co-varies with traffic-related pollutants
  and is affected by humidity/temperature via sensor cross-sensitivity.
"""))

cells.append(("code", """\
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

pd.set_option("display.max_columns", 30)

TARGET = "CO(GT)"
HORIZON = 6          # predict this many hours ahead
LAGS = [1, 2, 3, 6, 12, 24]
ROLL_WINDOWS = [3, 6, 24]

df = pd.read_csv("../data/processed/air_quality_clean.csv", index_col="timestamp", parse_dates=True)
print(df.shape)
df.head()
"""))

cells.append(("markdown", "## 1. Cyclical time encodings"))

cells.append(("code", """\
df["hour_sin"] = np.sin(2 * np.pi * df.index.hour / 24)
df["hour_cos"] = np.cos(2 * np.pi * df.index.hour / 24)
df["dow_sin"] = np.sin(2 * np.pi * df.index.dayofweek / 7)
df["dow_cos"] = np.cos(2 * np.pi * df.index.dayofweek / 7)
df["month_sin"] = np.sin(2 * np.pi * df.index.month / 12)
df["month_cos"] = np.cos(2 * np.pi * df.index.month / 12)
df["is_weekend"] = (df.index.dayofweek >= 5).astype(int)

df[["hour_sin", "hour_cos", "dow_sin", "dow_cos"]].head()
"""))

cells.append(("markdown", "## 2. Lag features"))

cells.append(("code", """\
SENSOR_COLS = [
    "CO(GT)", "PT08.S1(CO)", "C6H6(GT)", "PT08.S2(NMHC)", "NOx(GT)",
    "PT08.S3(NOx)", "NO2(GT)", "PT08.S4(NO2)", "PT08.S5(O3)", "T", "RH", "AH",
]

lag_features = {}
for col in SENSOR_COLS:
    for lag in LAGS:
        lag_features[f"{col}_lag{lag}"] = df[col].shift(lag)
df = pd.concat([df, pd.DataFrame(lag_features, index=df.index)], axis=1)

print(f"Added {len(SENSOR_COLS) * len(LAGS)} lag features.")
"""))

cells.append(("markdown", "## 3. Rolling window statistics\\n\\nComputed strictly on **past** data (shifted by 1 hour first) to avoid leaking the current reading into its own rolling stats."))

cells.append(("code", """\
roll_features = {}
for col in SENSOR_COLS:
    shifted = df[col].shift(1)  # ensure window only sees the past, not current row
    for w in ROLL_WINDOWS:
        roll_features[f"{col}_roll{w}_mean"] = shifted.rolling(w).mean()
        roll_features[f"{col}_roll{w}_std"] = shifted.rolling(w).std()
df = pd.concat([df, pd.DataFrame(roll_features, index=df.index)], axis=1)

print(f"Added {len(SENSOR_COLS) * len(ROLL_WINDOWS) * 2} rolling features.")
print("Total feature columns so far:", df.shape[1])
"""))

cells.append(("markdown", "## 4. Construct the forecasting target\\n\\n`y` = CO(GT) shifted `HORIZON` hours into the future, relative to each row's feature timestamp."))

cells.append(("code", """\
df["y_target"] = df[TARGET].shift(-HORIZON)

# Drop rows that don't have a full lag/rolling history yet, or no future target
# (these only occur at the very start and very end of the series).
before = len(df)
df_model = df.dropna().copy()
after = len(df_model)
print(f"Dropped {before - after} rows lacking full lag/rolling history or future target.")
print(f"Final modeling table: {df_model.shape}")
"""))

cells.append(("markdown", """\
## 5. Chronological train / validation / test split

**Critical for time series**: a random shuffle split would leak future information into
training (since rolling/lag features at time *t* are correlated with neighbors at *t±1*),
producing an unrealistically optimistic validation score. We instead split strictly by
time: train on the earliest ~70%, validate on the next ~15%, test on the final ~15%,
preserving chronological order throughout.
"""))

cells.append(("code", """\
n = len(df_model)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

train_df = df_model.iloc[:train_end]
val_df = df_model.iloc[train_end:val_end]
test_df = df_model.iloc[val_end:]

print(f"Train: {train_df.index.min()} -> {train_df.index.max()}  ({len(train_df)} rows)")
print(f"Val:   {val_df.index.min()} -> {val_df.index.max()}  ({len(val_df)} rows)")
print(f"Test:  {test_df.index.min()} -> {test_df.index.max()}  ({len(test_df)} rows)")

fig, ax = plt.subplots(figsize=(14, 3))
ax.plot(train_df.index, train_df["y_target"], label="train", lw=0.6)
ax.plot(val_df.index, val_df["y_target"], label="val", lw=0.6)
ax.plot(test_df.index, test_df["y_target"], label="test", lw=0.6)
ax.legend()
ax.set_title("Chronological split of CO(GT) target across train/val/test")
plt.tight_layout()
plt.savefig("../figures/02_train_val_test_split.png", dpi=120)
plt.show()
"""))

cells.append(("markdown", "## 6. Save modeling tables"))

cells.append(("code", """\
train_df.to_csv("../data/processed/train.csv")
val_df.to_csv("../data/processed/val.csv")
test_df.to_csv("../data/processed/test.csv")

feature_cols = [c for c in df_model.columns if c != "y_target"]
import json
with open("../data/processed/feature_columns.json", "w") as f:
    json.dump({"feature_cols": feature_cols, "target": "y_target", "horizon": HORIZON}, f, indent=2)

print(f"Saved train/val/test splits and {len(feature_cols)} feature column names.")
"""))

build_notebook(cells, "/home/claude/iot-sensor-prediction/notebooks/02_feature_engineering.ipynb")
print("Build script complete")
