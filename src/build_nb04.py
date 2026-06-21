import sys
sys.path.insert(0, "/home/claude/iot-sensor-prediction/src")
from nb_builder import build_notebook

cells = []

cells.append(("markdown", """\
# 04 — Evaluation & Visualization

This notebook produces the final ground-truth-vs-predicted comparison, error analysis,
and the visualizations called for in the assessment brief.
"""))

cells.append(("code", """\
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

pd.set_option("display.max_columns", 20)

preds = pd.read_csv("../data/processed/test_predictions.csv", index_col="timestamp", parse_dates=True)
results_summary = pd.read_csv("../data/processed/model_results.csv", index_col="label")
preds.head()
"""))

cells.append(("markdown", "## 1. Final metrics table"))

cells.append(("code", """\
final_metrics = {}
for col, label in [("naive_pred", "Naive persistence"), ("lgb_pred", "LightGBM"), ("lstm_pred", "LSTM")]:
    sub = preds.dropna(subset=[col])
    rmse = np.sqrt(mean_squared_error(sub["y_true"], sub[col]))
    mae = mean_absolute_error(sub["y_true"], sub[col])
    r2 = r2_score(sub["y_true"], sub[col])
    final_metrics[label] = {"RMSE": rmse, "MAE": mae, "R2": r2, "n_test_points": len(sub)}

metrics_df = pd.DataFrame(final_metrics).T
metrics_df
"""))

cells.append(("markdown", """\
**Interpretation.** Both models cut RMSE roughly in half relative to the naive
persistence baseline, confirming the engineered features (and the LSTM's learned
temporal representations) carry real predictive signal beyond "assume nothing changes."
LightGBM and the LSTM perform comparably — LightGBM has a very slight edge, which is a
common and well-documented finding for small-to-medium tabular time-series problems:
gradient-boosted trees on well-engineered lag/rolling features are often competitive
with, or better than, recurrent architectures unless there's substantially more data or
much longer-range temporal dependencies than a 24-hour lookback captures.
"""))

cells.append(("markdown", "## 2. Ground truth vs. predicted — full test period"))

cells.append(("code", """\
fig, ax = plt.subplots(figsize=(16, 5))
ax.plot(preds.index, preds["y_true"], label="Ground truth", color="black", lw=1)
ax.plot(preds.index, preds["lgb_pred"], label="LightGBM prediction", color="steelblue", lw=1, alpha=0.85)
ax.plot(preds.index, preds["lstm_pred"], label="LSTM prediction", color="seagreen", lw=1, alpha=0.7)
ax.set_title("CO(GT) — 6h-ahead forecast vs. ground truth (full test period)")
ax.set_ylabel("CO concentration (mg/m³)")
ax.legend()
plt.tight_layout()
plt.savefig("../figures/04_full_test_period.png", dpi=120)
plt.show()
"""))

cells.append(("markdown", "## 3. Zoomed-in window for visual clarity"))

cells.append(("code", """\
window = preds.loc["2005-02-10":"2005-02-20"]

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(window.index, window["y_true"], label="Ground truth", color="black", lw=1.5, marker="o", ms=2)
ax.plot(window.index, window["lgb_pred"], label="LightGBM", color="steelblue", lw=1.5)
ax.plot(window.index, window["lstm_pred"], label="LSTM", color="seagreen", lw=1.5, ls="--")
ax.set_title("CO(GT) forecast vs. ground truth — 10-day zoom")
ax.set_ylabel("CO concentration (mg/m³)")
ax.legend()
plt.tight_layout()
plt.savefig("../figures/04_zoomed_window.png", dpi=120)
plt.show()
"""))

cells.append(("markdown", "## 4. Residual / error analysis"))

cells.append(("code", """\
preds["lgb_error"] = preds["lgb_pred"] - preds["y_true"]
preds["lstm_error"] = preds["lstm_pred"] - preds["y_true"]

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].hist(preds["lgb_error"].dropna(), bins=40, color="steelblue", alpha=0.8)
axes[0].axvline(0, color="black", lw=1)
axes[0].set_title("LightGBM residuals")
axes[0].set_xlabel("Prediction error (mg/m³)")

axes[1].hist(preds["lstm_error"].dropna(), bins=40, color="seagreen", alpha=0.8)
axes[1].axvline(0, color="black", lw=1)
axes[1].set_title("LSTM residuals")
axes[1].set_xlabel("Prediction error (mg/m³)")

plt.tight_layout()
plt.savefig("../figures/04_residual_distributions.png", dpi=120)
plt.show()

print("LightGBM residual mean (bias):", preds["lgb_error"].mean().round(4))
print("LSTM residual mean (bias):    ", preds["lstm_error"].mean().round(4))
"""))

cells.append(("markdown", """\
**Interpretation.** Residuals for both models are centered close to zero (no strong
systematic bias), with the bulk of errors within roughly ±1 mg/m³ — consistent with
the RMSE figures above. Neither model shows a strong directional bias, which suggests
the remaining error is closer to genuine forecasting uncertainty (real future
unpredictability — e.g. a sudden traffic event) rather than a fixable, systematic model
flaw.
"""))

cells.append(("markdown", "## 5. Scatter: predicted vs. actual"))

cells.append(("code", """\
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
lims = [preds["y_true"].min() - 0.5, preds["y_true"].max() + 0.5]

axes[0].scatter(preds["y_true"], preds["lgb_pred"], s=8, alpha=0.4, color="steelblue")
axes[0].plot(lims, lims, color="black", lw=1, ls="--")
axes[0].set_title(f"LightGBM (R² = {metrics_df.loc['LightGBM', 'R2']:.3f})")
axes[0].set_xlabel("Actual CO(GT)")
axes[0].set_ylabel("Predicted CO(GT)")

axes[1].scatter(preds["y_true"], preds["lstm_pred"], s=8, alpha=0.4, color="seagreen")
axes[1].plot(lims, lims, color="black", lw=1, ls="--")
axes[1].set_title(f"LSTM (R² = {metrics_df.loc['LSTM', 'R2']:.3f})")
axes[1].set_xlabel("Actual CO(GT)")

plt.tight_layout()
plt.savefig("../figures/04_scatter_actual_vs_predicted.png", dpi=120)
plt.show()
"""))

cells.append(("markdown", "## 6. Summary"))

cells.append(("code", """\
print("=" * 60)
print("FINAL MODEL EVALUATION SUMMARY")
print("=" * 60)
print(metrics_df.round(4).to_string())
print()
print(f"Best model: {metrics_df['RMSE'].idxmin()} "
      f"(RMSE={metrics_df['RMSE'].min():.4f} mg/m³, "
      f"a {(1 - metrics_df['RMSE'].min()/metrics_df.loc['Naive persistence','RMSE'])*100:.1f}% "
      f"improvement over naive persistence)")
"""))

build_notebook(cells, "/home/claude/iot-sensor-prediction/notebooks/04_evaluation.ipynb")
print("Build script complete")
