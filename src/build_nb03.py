import sys
sys.path.insert(0, "/home/claude/iot-sensor-prediction/src")
from nb_builder import build_notebook

cells = []

cells.append(("markdown", """\
# 03 — Modeling: CO Concentration Forecasting (6h ahead)

**Architecture selection rationale.** We deliberately compare two model families rather
than committing to one:

1. **LightGBM (gradient-boosted trees)** — a strong, fast baseline for tabular
   time-series-as-features problems. Handles non-linear interactions between lag/rolling
   features natively, is robust to irrelevant features (the model can ignore them), and
   trains in seconds even with 160+ engineered features. This is the realistic
   "production-first" choice for an IoT forecasting service: cheap to retrain, easy to
   deploy, interpretable via feature importance.
2. **LSTM (sequential neural network)** — trained directly on the raw windowed time
   series (not the hand-engineered lag/rolling table), to test whether a model that
   learns its own temporal representations outperforms manual feature engineering.

**Overfitting safeguards for time series specifically:**
- Strict **chronological** train/val/test split (done in notebook 02) — never randomly
  shuffled, since adjacent hours are highly correlated and a shuffle would leak future
  context into training.
- **Early stopping** on the validation set for both models (LightGBM via
  `early_stopping_rounds`, LSTM via a validation-loss callback), so neither model trains
  past the point where validation performance stops improving.
- For LightGBM: explicit **regularization** (`max_depth`, `min_child_samples`,
  L1/L2 terms) plus a **modest number of trees** rather than unlimited boosting rounds.
- For the LSTM: **dropout** between layers and a **small hidden size** relative to the
  amount of training data we have (~6,500 hourly rows is not large for a deep model).
- A **naive persistence baseline** (predict the last known value) is included so both
  models are honestly benchmarked against "doing nothing clever."
"""))

cells.append(("code", """\
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error
import lightgbm as lgb

np.random.seed(42)

train_df = pd.read_csv("../data/processed/train.csv", index_col="timestamp", parse_dates=True)
val_df = pd.read_csv("../data/processed/val.csv", index_col="timestamp", parse_dates=True)
test_df = pd.read_csv("../data/processed/test.csv", index_col="timestamp", parse_dates=True)

with open("../data/processed/feature_columns.json") as f:
    meta = json.load(f)
feature_cols = meta["feature_cols"]
TARGET_COL = meta["target"]
HORIZON = meta["horizon"]

print(f"Forecasting horizon: {HORIZON}h ahead")
print(f"Features: {len(feature_cols)}  Train: {len(train_df)}  Val: {len(val_df)}  Test: {len(test_df)}")
"""))

cells.append(("markdown", "## 1. Naive persistence baseline\\n\\n\"Predict the last known CO(GT) reading\" — the honest floor every real model must beat."))

cells.append(("code", """\
def evaluate(y_true, y_pred, label):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    print(f"{label:25s}  RMSE={rmse:.4f}   MAE={mae:.4f}")
    return {"label": label, "rmse": rmse, "mae": mae}


results = []

naive_pred = test_df["CO(GT)_lag1"].values  # most recent known reading, carried forward
results.append(evaluate(test_df[TARGET_COL], naive_pred, "Naive persistence"))
"""))

cells.append(("markdown", "## 2. LightGBM model"))

cells.append(("code", """\
X_train, y_train = train_df[feature_cols], train_df[TARGET_COL]
X_val, y_val = val_df[feature_cols], val_df[TARGET_COL]
X_test, y_test = test_df[feature_cols], test_df[TARGET_COL]

lgb_model = lgb.LGBMRegressor(
    n_estimators=2000,
    learning_rate=0.02,
    max_depth=6,
    num_leaves=31,
    min_child_samples=20,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=0.5,
    random_state=42,
    verbose=-1,
)

lgb_model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    eval_metric="rmse",
    callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
)

print(f"Best iteration (early stopping): {lgb_model.best_iteration_}")
lgb_pred = lgb_model.predict(X_test)
results.append(evaluate(y_test, lgb_pred, "LightGBM"))
"""))

cells.append(("markdown", "### Feature importance"))

cells.append(("code", """\
importances = pd.Series(lgb_model.feature_importances_, index=feature_cols).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(8, 6))
importances.head(15).iloc[::-1].plot.barh(ax=ax, color="steelblue")
ax.set_title("Top 15 LightGBM feature importances")
plt.tight_layout()
plt.savefig("../figures/03_lgb_feature_importance.png", dpi=120)
plt.show()

importances.head(15)
"""))

cells.append(("markdown", """\
## 3. LSTM sequence model

Unlike LightGBM (which consumes hand-built lag/rolling features), the LSTM is given the
**raw windowed time series** directly — `LOOKBACK` hours of the core sensor readings,
letting the network learn its own temporal representation rather than relying on our
manually engineered statistics.
"""))

cells.append(("code", """\
import tensorflow as tf
from tensorflow.keras import layers, callbacks
from sklearn.preprocessing import StandardScaler

tf.random.set_seed(42)

LOOKBACK = 24  # hours of raw history fed into the LSTM
RAW_COLS = [
    "CO(GT)", "PT08.S1(CO)", "C6H6(GT)", "PT08.S2(NMHC)", "NOx(GT)",
    "PT08.S3(NOx)", "NO2(GT)", "PT08.S4(NO2)", "PT08.S5(O3)", "T", "RH", "AH",
]

# Reload the cleaned (pre-feature-engineering) series so we control the raw window ourselves
clean = pd.read_csv("../data/processed/air_quality_clean.csv", index_col="timestamp", parse_dates=True)

scaler = StandardScaler()
scaler.fit(clean.loc[train_df.index[0]:train_df.index[-1], RAW_COLS])


def make_sequences(full_df, split_index, lookback, horizon, target_col="CO(GT)"):
    \"\"\"Build (lookback x n_features) windows -> scalar target, `horizon` hours ahead,
    restricted to rows whose target timestamp falls inside `split_index` (the
    chronological split boundaries established in notebook 02).\"\"\"
    scaled = pd.DataFrame(
        scaler.transform(full_df[RAW_COLS]), index=full_df.index, columns=RAW_COLS
    )
    X, y, idx = [], [], []
    values = scaled.values
    target_values = full_df[target_col].values
    for i in range(lookback, len(full_df) - horizon):
        ts = full_df.index[i]
        if ts not in split_index:
            continue
        X.append(values[i - lookback:i])
        y.append(target_values[i + horizon])
        idx.append(ts)
    return np.array(X), np.array(y), pd.DatetimeIndex(idx)


X_train_lstm, y_train_lstm, _ = make_sequences(clean, train_df.index, LOOKBACK, HORIZON)
X_val_lstm, y_val_lstm, _ = make_sequences(clean, val_df.index, LOOKBACK, HORIZON)
X_test_lstm, y_test_lstm, test_idx_lstm = make_sequences(clean, test_df.index, LOOKBACK, HORIZON)

print("Train:", X_train_lstm.shape, "Val:", X_val_lstm.shape, "Test:", X_test_lstm.shape)
"""))

cells.append(("code", """\
model = tf.keras.Sequential([
    layers.Input(shape=(LOOKBACK, len(RAW_COLS))),
    layers.LSTM(32, return_sequences=True),
    layers.Dropout(0.2),
    layers.LSTM(16),
    layers.Dropout(0.2),
    layers.Dense(8, activation="relu"),
    layers.Dense(1),
])
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss="mse")
model.summary()
"""))

cells.append(("code", """\
early_stop = callbacks.EarlyStopping(
    monitor="val_loss", patience=10, restore_best_weights=True
)

history = model.fit(
    X_train_lstm, y_train_lstm,
    validation_data=(X_val_lstm, y_val_lstm),
    epochs=100,
    batch_size=64,
    callbacks=[early_stop],
    verbose=0,
)

print(f"Stopped after {len(history.history['loss'])} epochs "
      f"(best val_loss={min(history.history['val_loss']):.4f})")

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(history.history["loss"], label="train loss")
ax.plot(history.history["val_loss"], label="val loss")
ax.set_xlabel("epoch")
ax.set_ylabel("MSE (scaled target)")
ax.legend()
ax.set_title("LSTM training curve")
plt.tight_layout()
plt.savefig("../figures/03_lstm_training_curve.png", dpi=120)
plt.show()
"""))

cells.append(("code", """\
lstm_pred = model.predict(X_test_lstm, verbose=0).flatten()
results.append(evaluate(y_test_lstm, lstm_pred, "LSTM"))
"""))

cells.append(("markdown", "## 4. Results comparison"))

cells.append(("code", """\
results_df = pd.DataFrame(results).set_index("label")
print(results_df.round(4))

fig, ax = plt.subplots(figsize=(6, 4))
results_df["rmse"].plot.bar(ax=ax, color=["gray", "steelblue", "seagreen"])
ax.set_ylabel("RMSE (mg/m³)")
ax.set_title(f"Test-set RMSE — {HORIZON}h-ahead CO(GT) forecast")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("../figures/03_model_comparison.png", dpi=120)
plt.show()
"""))

cells.append(("markdown", "## 5. Save artifacts for the evaluation notebook"))

cells.append(("code", """\
import pickle

with open("../models/lgb_model.pkl", "wb") as f:
    pickle.dump(lgb_model, f)
model.save("../models/lstm_model.keras")

predictions_df = pd.DataFrame({
    "timestamp": test_df.index,
    "y_true": y_test.values,
    "naive_pred": naive_pred,
    "lgb_pred": lgb_pred,
}).set_index("timestamp")

# LSTM predictions are aligned to test_idx_lstm (may have slightly fewer rows
# at the test-set boundary due to the lookback window) — join, don't assume equal length.
lstm_pred_series = pd.Series(lstm_pred, index=test_idx_lstm, name="lstm_pred")
predictions_df = predictions_df.join(lstm_pred_series)

predictions_df.to_csv("../data/processed/test_predictions.csv")
results_df.to_csv("../data/processed/model_results.csv")

print("Saved models and predictions for notebook 04.")
predictions_df.head()
"""))

build_notebook(cells, "/home/claude/iot-sensor-prediction/notebooks/03_modeling.ipynb")
print("Build script complete")
