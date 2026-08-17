"""
04_visualizations.py
EGFR (CHEMBL203) QSAR regression - pipeline figures

Reads the CURRENT column names produced by 03_model_training.py:
    QSAR_train_vs_test_cv_metrics.csv:
        Model, Train_R2_Mean, Test_R2_Mean, Test_R2_STD,
        Train_RMSE_Mean, Test_RMSE_Mean, R2_Gap (Train - Test)
    Scaffold_Split_Results.csv:
        Model, Scaffold_R2_Mean, Scaffold_R2_STD, Scaffold_RMSE_Mean,
        Stratified_CV_R2, Leakage_Effect
    Model_Selection_Summary.csv:
        Model, Test_R2_Mean, Scaffold_R2_Mean, CV_Rank, Scaffold_Rank, Avg_Rank
    <ModelName>_OOF_Predictions.csv:
        y_true, y_pred_oof, residual
    Y_Randomization_Result.csv:
        Model, Real_R2, Scrambled_R2_Mean, Scrambled_R2_All

Produces:
    pIC50_Distribution.png
    <ModelName>_OOF_Scatter_Hexbin.png
    <ModelName>_Residuals_Plot.png
    Model_Comparison_Barchart.png     (CV vs scaffold-split R2, per model)
    Y_Randomization_Barchart.png      (real vs scrambled R2)

Missing input files are skipped with a warning rather than crashing.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def safe_read_csv(path):
    p = Path(path)
    if not p.exists():
        print(f"  WARNING: {path} not found - skipping the figure(s) that need it.")
        return None
    return pd.read_csv(path)


def get_best_model_name(selection_path="Model_Selection_Summary.csv"):
    """Reads back which model 03_model_training.py picked as the overall
    winner, so the OOF/residual figures below point at the right files."""
    df = safe_read_csv(selection_path)
    if df is None:
        return None
    best_name = df.iloc[0]["Model"]
    print(f"  Best model per Model_Selection_Summary.csv: {best_name}")
    return best_name


# ---------------------------------------------------------------------------
# 1. pIC50 distribution
# ---------------------------------------------------------------------------
def pic50_distribution(descriptors_path="Descriptors_EGFR.csv"):
    print("[1] pIC50 distribution...")
    df = safe_read_csv(descriptors_path)
    if df is None:
        return
    y = df["pIC50"]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.hist(y, bins=50, color="#4C72B0", alpha=0.75, edgecolor="white",
            linewidth=0.4, density=True, label="Histogram")

    from scipy.stats import gaussian_kde
    kde = gaussian_kde(y)
    xs = np.linspace(y.min(), y.max(), 300)
    ax.plot(xs, kde(xs), color="#C44E52", linewidth=2, label="KDE")

    ax.axvline(y.mean(), color="black", linestyle="--", linewidth=1.2,
               label=f"Mean = {y.mean():.2f}")
    ax.axvline(y.median(), color="grey", linestyle=":", linewidth=1.2,
               label=f"Median = {y.median():.2f}")

    ax.set_xlabel("pIC50")
    ax.set_ylabel("Density")
    ax.set_title(f"pIC50 Distribution (n = {len(y)})")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig("pIC50_Distribution.png")
    plt.close()
    print("    Saved pIC50_Distribution.png\n")


# ---------------------------------------------------------------------------
# 2. Best-model OOF scatter (hexbin density - avoids overplotting at n~8800)
# ---------------------------------------------------------------------------
def oof_scatter_hexbin(model_name):
    print(f"[2] {model_name} OOF scatter (hexbin density)...")
    df = safe_read_csv(f"{model_name}_OOF_Predictions.csv")
    if df is None:
        return

    y_true, y_pred = df["y_true"], df["y_pred_oof"]
    r2 = 1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - y_true.mean()) ** 2)
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))

    fig, ax = plt.subplots(figsize=(7.5, 7))
    hb = ax.hexbin(y_true, y_pred, gridsize=45, cmap="viridis", mincnt=1)
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax.plot(lims, lims, "r--", linewidth=2, label="Ideal (y = x)")

    ax.set_xlabel("Experimental pIC50")
    ax.set_ylabel("Predicted pIC50 (out-of-fold)")
    ax.set_title(f"{model_name} Out-of-Fold Predictions (density)")
    ax.text(0.05, 0.92, f"R\u00b2 = {r2:.3f}\nRMSE = {rmse:.3f}",
            transform=ax.transAxes, fontsize=12, va="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="grey"))
    ax.legend(loc="lower right", frameon=False)
    cbar = fig.colorbar(hb, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Compound count")
    plt.tight_layout()
    plt.savefig(f"{model_name}_OOF_Scatter_Hexbin.png")
    plt.close()
    print(f"    Saved {model_name}_OOF_Scatter_Hexbin.png\n")


# ---------------------------------------------------------------------------
# 3. Residuals plot
# ---------------------------------------------------------------------------
def residuals_plot(model_name):
    print(f"[3] {model_name} residuals plot...")
    df = safe_read_csv(f"{model_name}_OOF_Predictions.csv")
    if df is None:
        return

    fig, ax = plt.subplots(figsize=(9, 5.5))
    hb = ax.hexbin(df["y_pred_oof"], df["residual"], gridsize=45,
                    cmap="coolwarm", mincnt=1)
    ax.axhline(0, color="black", linewidth=1.2)

    sorted_df = df.sort_values("y_pred_oof")
    window = max(50, len(sorted_df) // 40)
    trend = sorted_df["residual"].rolling(window, center=True, min_periods=10).mean()
    ax.plot(sorted_df["y_pred_oof"], trend, color="black", linewidth=2,
            label="Local mean residual")

    ax.set_xlabel("Predicted pIC50 (out-of-fold)")
    ax.set_ylabel("Residual (Experimental - Predicted)")
    ax.set_title(f"{model_name} Residuals vs. Predicted pIC50")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(f"{model_name}_Residuals_Plot.png")
    plt.close()
    print(f"    Saved {model_name}_Residuals_Plot.png\n")


# ---------------------------------------------------------------------------
# 4. Model comparison: stratified-CV R2 vs scaffold-split R2, per model
# ---------------------------------------------------------------------------
def model_comparison_barchart(cv_path="QSAR_train_vs_test_cv_metrics.csv",
                               scaffold_path="Scaffold_Split_Results.csv"):
    print("[4] Model comparison bar chart (CV vs scaffold split)...")
    cv_df = safe_read_csv(cv_path)
    scaffold_df = safe_read_csv(scaffold_path)
    if cv_df is None:
        return

    cv_df = cv_df.sort_values("Test_R2_Mean", ascending=False).reset_index(drop=True)
    models = cv_df["Model"].tolist()
    cv_r2 = cv_df["Test_R2_Mean"].values
    cv_err = cv_df["Test_R2_STD"].values

    scaffold_r2 = np.full(len(models), np.nan)
    scaffold_err = np.full(len(models), np.nan)
    if scaffold_df is not None:
        r2_map = dict(zip(scaffold_df["Model"], scaffold_df["Scaffold_R2_Mean"]))
        std_map = dict(zip(scaffold_df["Model"], scaffold_df["Scaffold_R2_STD"]))
        scaffold_r2 = np.array([r2_map.get(m, np.nan) for m in models])
        scaffold_err = np.array([std_map.get(m, np.nan) for m in models])

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.bar(x - width / 2, cv_r2, width, yerr=cv_err, capsize=4,
           label="Stratified 10-fold CV", color="#4C72B0")
    ax.bar(x + width / 2, scaffold_r2, width, yerr=scaffold_err, capsize=4,
           label="Scaffold split (5-fold GroupKFold)", color="#DD8452")

    for i, (cv, sc) in enumerate(zip(cv_r2, scaffold_r2)):
        if not np.isnan(sc):
            ax.annotate(f"{cv - sc:+.2f}", xy=(x[i] + width / 2, sc),
                        xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=10, color="#DD8452")

    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("R\u00b2")
    ax.set_title("Model Comparison: Cross-Validation vs. Scaffold-Split R\u00b2")
    ax.legend(frameon=False)
    finite_vals = [v for v in list(cv_r2) + list(scaffold_r2) if np.isfinite(v)]
    ax.set_ylim(min(0, min(finite_vals) * 1.15), max(finite_vals) * 1.25)
    plt.tight_layout()
    plt.savefig("Model_Comparison_Barchart.png")
    plt.close()
    print("    Saved Model_Comparison_Barchart.png\n")


# ---------------------------------------------------------------------------
# 5. Y-randomization: real vs. mean scrambled R2
# ---------------------------------------------------------------------------
def y_randomization_barchart(yrand_path="Y_Randomization_Result.csv"):
    print("[5] Y-randomization bar chart...")
    df = safe_read_csv(yrand_path)
    if df is None:
        return
    row = df.iloc[0]

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    bars = ax.bar(["Real labels", "Scrambled\n(mean)"],
                   [row["Real_R2"], row["Scrambled_R2_Mean"]],
                   color=["#4C72B0", "#B0B0B0"])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("R\u00b2")
    ax.set_title(f"Y-Randomization Control ({row['Model']})")
    for b in bars:
        h = b.get_height()
        ax.annotate(f"{h:.3f}", xy=(b.get_x() + b.get_width() / 2, h),
                    xytext=(0, 6 if h >= 0 else -14), textcoords="offset points",
                    ha="center", fontsize=11)
    plt.tight_layout()
    plt.savefig("Y_Randomization_Barchart.png")
    plt.close()
    print("    Saved Y_Randomization_Barchart.png\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    pic50_distribution()

    best_name = get_best_model_name()
    if best_name is None:
        print("  Skipping OOF/residual figures (no Model_Selection_Summary.csv).\n")
    else:
        oof_scatter_hexbin(best_name)
        residuals_plot(best_name)

    model_comparison_barchart()
    y_randomization_barchart()
    print("Done.")
