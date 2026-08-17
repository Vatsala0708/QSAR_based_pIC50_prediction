"""
05_applicability_domain.py
EGFR (CHEMBL203) QSAR regression - Williams plot (applicability domain)

Standard OECD/QSAR applicability-domain figure: leverage (how far a
compound sits from the centroid of descriptor space, computed on the
SAME descriptor matrix used for modeling) on the x-axis, standardized
residuals on the y-axis. A compound is flagged as outside the model's
applicability domain if either:
  - |standardized residual| > 3   (response outlier)
  - leverage > h*                 (structural/descriptor-space outlier),
    where h* = 3(p+1)/n is the standard critical-leverage threshold

This is model-agnostic for the leverage axis (it only depends on the
descriptor matrix). For the residual axis, it defaults to whichever
model 03_model_training.py selected as the overall best model (based on
both 10-fold CV and scaffold-split CV - see Model_Selection_Summary.csv),
since that model's OOF predictions are already leakage-free (each
compound's prediction comes from a fold that never saw it in training).

Inputs (must be row-aligned - both come from the same load_data() call
in 03_model_training.py, so their row order already matches):
    Descriptors_EGFR_reduced.csv         (Smiles, pIC50, descriptors...)
    Model_Selection_Summary.csv          (used to find the winning model)
    <ModelName>_OOF_Predictions.csv      (y_true, y_pred_oof, residual)

Output:
    Williams_Plot.png
    Applicability_Domain_Flags.csv   (per-compound leverage/residual/flag)
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

RESID_THRESHOLD = 3.0   # |standardized residual| beyond this = response outlier


def safe_read_csv(path):
    p = Path(path)
    if not p.exists():
        return None
    return pd.read_csv(path)


def get_best_model_name(selection_path="Model_Selection_Summary.csv"):
    df = safe_read_csv(selection_path)
    if df is None:
        return None
    return df.iloc[0]["Model"]


def compute_leverage(X):
    """Hat-matrix diagonal h_ii = x_i (X'X)^+ x_i' on standardized X.
    Uses a pseudo-inverse (not a plain inverse) since descriptor columns
    are still correlated even after pruning, so X'X is often near-singular."""
    Xs = (X - X.mean()) / X.std(ddof=0).replace(0, 1)
    Xv = Xs.values
    XtX_pinv = np.linalg.pinv(Xv.T @ Xv)
    # h_ii = x_i @ (X'X)^+ @ x_i'  for every row, vectorized
    leverage = np.einsum('ij,jk,ik->i', Xv, XtX_pinv, Xv)
    return leverage


def williams_plot(descriptors_path="Descriptors_EGFR_reduced.csv", oof_path=None):
    print("[Williams Plot] Loading descriptor matrix and OOF predictions...")

    if oof_path is None:
        best_name = get_best_model_name()
        if best_name is None:
            print("ERROR: Model_Selection_Summary.csv not found and no oof_path "
                  "given. Run 03_model_training.py first, or pass oof_path "
                  "explicitly.")
            return
        oof_path = f"{best_name}_OOF_Predictions.csv"
        print(f"  Using best model per Model_Selection_Summary.csv: {best_name}")

    desc_df = safe_read_csv(descriptors_path)
    oof_df = safe_read_csv(oof_path)
    if desc_df is None:
        print(f"ERROR: {descriptors_path} not found. Run 02_descriptor_calculation.py first.")
        return
    if oof_df is None:
        print(f"ERROR: {oof_path} not found. Run 03_model_training.py first.")
        return

    if len(desc_df) != len(oof_df):
        print(f"ERROR: row-count mismatch ({len(desc_df)} descriptors vs "
              f"{len(oof_df)} OOF predictions) - these must come from the "
              f"same load_data() call in 03_model_training.py. Aborting.")
        return

    X = desc_df.drop(columns=[c for c in ["Smiles", "pIC50"] if c in desc_df.columns])
    n, p = X.shape
    print(f"  {n} compounds x {p} descriptors")

    print("  Computing leverage (hat-matrix diagonal via pseudo-inverse)...")
    leverage = compute_leverage(X)

    residual = oof_df["residual"].values
    std_residual = residual / residual.std(ddof=0)

    h_star = 3 * (p + 1) / n
    print(f"  Critical leverage h* = 3(p+1)/n = {h_star:.4f}")

    outside_leverage = leverage > h_star
    outside_residual = np.abs(std_residual) > RESID_THRESHOLD
    outside_ad = outside_leverage | outside_residual
    print(f"  {outside_leverage.sum()} compounds beyond critical leverage")
    print(f"  {outside_residual.sum()} compounds beyond |std. residual| > {RESID_THRESHOLD}")
    print(f"  {outside_ad.sum()} compounds outside the applicability domain overall "
          f"({100 * outside_ad.mean():.1f}%)")

    # -----------------------------------------------------------------
    # Save per-compound flags (useful for filtering virtual-screening
    # candidates, or for an appendix table)
    # -----------------------------------------------------------------
    flags = pd.DataFrame({
        "Smiles": desc_df["Smiles"] if "Smiles" in desc_df.columns else np.arange(n),
        "pIC50": desc_df["pIC50"] if "pIC50" in desc_df.columns else oof_df["y_true"],
        "Leverage": leverage,
        "Standardized_Residual": std_residual,
        "Outside_Leverage": outside_leverage,
        "Outside_Residual": outside_residual,
        "Outside_AD": outside_ad,
    })
    flags.to_csv("Applicability_Domain_Flags.csv", index=False)
    print("  Saved Applicability_Domain_Flags.csv")

    # -----------------------------------------------------------------
    # Plot
    # -----------------------------------------------------------------
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 200, "font.size": 12,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })

    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    ax.scatter(leverage[~outside_ad], std_residual[~outside_ad],
               s=18, alpha=0.5, color="#4C72B0", edgecolor="none",
               label="Within applicability domain")
    ax.scatter(leverage[outside_ad], std_residual[outside_ad],
               s=28, alpha=0.85, color="#C44E52", edgecolor="k", linewidth=0.4,
               label="Outside applicability domain")

    ax.axhline(RESID_THRESHOLD, color="grey", linestyle="--", linewidth=1.2)
    ax.axhline(-RESID_THRESHOLD, color="grey", linestyle="--", linewidth=1.2)
    ax.axvline(h_star, color="grey", linestyle="--", linewidth=1.2,
               label=f"h* = {h_star:.3f}")

    ax.set_xlabel("Leverage (h)")
    ax.set_ylabel("Standardized Residual")
    ax.set_title("Williams Plot - Applicability Domain "
                  f"({100 * (1 - outside_ad.mean()):.1f}% of compounds within domain)")
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    plt.tight_layout()
    plt.savefig("Williams_Plot.png")
    plt.close()
    print("  Saved Williams_Plot.png\n")


if __name__ == "__main__":
    williams_plot()
