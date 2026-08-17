"""
03_model_training.py
EGFR (CHEMBL203) QSAR regression - consolidated benchmarking pipeline

This replaces the previous 03_model_training.py + 03b_svr_oof.py pair.
03b is no longer needed - its SVR out-of-fold logic is now just one
branch of the generic run_oof_predictions() function below, which works
for any of the four candidate models.

Old behaviour: SHAP was always computed for XGBoost, regardless of
whether XGBoost actually won.
New behaviour: the overall best model is selected using BOTH the
10-fold stratified CV and the 5-fold scaffold-split (GroupKFold) CV
(see select_best_model()), and OOF predictions + SHAP are computed for
THAT model only. If the winner is a tree model (RandomForest/XGBoost),
SHAP is exact and out-of-fold via shap.TreeExplainer, same rigor as
before. If the winner is RidgeCV or SVR, there's no fast exact SHAP
method, so SHAP is computed once on a single train/test split with a
capped background/explain sample (shap.Explainer, Permutation backend)
to keep runtime reasonable - this is explicitly logged, not silent.

Inputs:
  - Descriptors_EGFR_reduced.csv (correlation-pruned RDKit descriptors)

Outputs:
  - QSAR_train_vs_test_cv_metrics.csv
  - Scaffold_Split_Results.csv (5-fold GroupKFold across all models)
  - Model_Selection_Summary.csv                    [NEW]
  - <ModelName>_OOF_Predictions.csv                [renamed, generic]
  - <ModelName>_OOF_Scatter_Hexbin.png             [renamed, generic]
  - <ModelName>_Global_SHAP_Bar.png / _Beeswarm.png / _Importance.csv
  - Y_Randomization_Result.csv
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import (StratifiedKFold, GroupKFold,
                                      train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

RDLogger.DisableLog('rdApp.*')

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_JOBS = 4

# SHAP sample caps for non-tree models (RidgeCV / SVR), see run_shap_analysis()
SHAP_MAX_BACKGROUND = 100
SHAP_MAX_EXPLAIN = 300

TREE_MODELS = (RandomForestRegressor, XGBRegressor)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_data(filepath="Descriptors_EGFR_reduced.csv"):
    df = pd.read_csv(filepath)
    smiles = df["Smiles"] if "Smiles" in df.columns else None
    cols_to_drop = [col for col in ["Smiles", "pIC50"] if col in df.columns]
    X = df.drop(columns=cols_to_drop)
    y = df["pIC50"]
    return X, y, smiles


def final_estimator(model):
    """Unwrap a Pipeline (e.g. StandardScaler + RidgeCV/SVR) to get the
    actual estimator, so we can check its type for SHAP/tree dispatch."""
    return model.steps[-1][1] if hasattr(model, "steps") else model


# ---------------------------------------------------------------------------
# Step 1 — Stratified 10-fold CV benchmark
# ---------------------------------------------------------------------------
def evaluate_baseline_models(X, y, n_splits=10, random_state=RANDOM_STATE):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    models = {
        "RidgeCV": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-4, 4, 50))),
        "SVR": make_pipeline(StandardScaler(), SVR(kernel="rbf", C=1.5, epsilon=0.1)),
        "RandomForest": RandomForestRegressor(
            n_estimators=500, max_depth=14, min_samples_split=6,
            min_samples_leaf=5, max_features=0.25,
            random_state=random_state, n_jobs=N_JOBS,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=500, learning_rate=0.025, max_depth=4,
            min_child_weight=5, subsample=0.75, colsample_bytree=0.75,
            reg_alpha=1, reg_lambda=8,
            random_state=random_state, n_jobs=N_JOBS,
        ),
    }

    results = []
    print("=== 10-Fold Stratified Cross-Validation Benchmark ===")
    print(f"Evaluating {len(models)} models on {X.shape[1]} descriptors...\n")

    y_binned = pd.qcut(y, q=10, labels=False, duplicates="drop")

    for name, model in models.items():
        train_rmse_list, test_rmse_list = [], []
        train_r2_list, test_r2_list = [], []

        for train_idx, test_idx in skf.split(X, y_binned):
            X_train, X_val = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[test_idx]

            m = clone(model)
            m.fit(X_train, y_train)
            pred_train = m.predict(X_train)
            pred_val = m.predict(X_val)

            train_rmse_list.append(np.sqrt(mean_squared_error(y_train, pred_train)))
            test_rmse_list.append(np.sqrt(mean_squared_error(y_val, pred_val)))
            train_r2_list.append(r2_score(y_train, pred_train))
            test_r2_list.append(r2_score(y_val, pred_val))

        train_r2_mean = np.mean(train_r2_list)
        test_r2_mean = np.mean(test_r2_list)
        test_r2_std = np.std(test_r2_list)
        train_rmse_mean = np.mean(train_rmse_list)
        test_rmse_mean = np.mean(test_rmse_list)

        results.append({
            "Model": name,
            "Train_R2_Mean": train_r2_mean,
            "Test_R2_Mean": test_r2_mean,
            "Test_R2_STD": test_r2_std,
            "Train_RMSE_Mean": train_rmse_mean,
            "Test_RMSE_Mean": test_rmse_mean,
            "R2_Gap (Train - Test)": train_r2_mean - test_r2_mean,
        })

    results_df = pd.DataFrame(results).sort_values("Test_R2_Mean", ascending=False).reset_index(drop=True)
    results_df.to_csv("QSAR_train_vs_test_cv_metrics.csv", index=False)
    return results_df, models


# ---------------------------------------------------------------------------
# Step 2 — Multi-Model 5-Fold GroupKFold Scaffold Check
# ---------------------------------------------------------------------------
def scaffold_of(smi):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return smi
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except Exception:
        return smi


def run_scaffold_checks(X, y, smiles, models, cv_summary, n_splits=5):
    print(f"\n=== 5-Fold Scaffold-Split Reality Check (GroupKFold across ALL models) ===")

    if smiles is None:
        print("No SMILES column provided — skipping scaffold check.")
        return None

    scaffolds = smiles.apply(scaffold_of)
    gkf = GroupKFold(n_splits=n_splits)

    results = []

    for name, model_template in models.items():
        r2_scores, rmse_scores = [], []

        for train_idx, test_idx in gkf.split(X, y, groups=scaffolds):
            X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
            y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]

            m = clone(model_template)
            m.fit(X_tr, y_tr)
            preds = m.predict(X_te)

            r2_scores.append(r2_score(y_te, preds))
            rmse_scores.append(np.sqrt(mean_squared_error(y_te, preds)))

        cv_r2 = cv_summary.loc[cv_summary["Model"] == name, "Test_R2_Mean"].values[0]
        mean_scaff_r2 = np.mean(r2_scores)

        results.append({
            "Model": name,
            "Scaffold_R2_Mean": mean_scaff_r2,
            "Scaffold_R2_STD": np.std(r2_scores),
            "Scaffold_RMSE_Mean": np.mean(rmse_scores),
            "Stratified_CV_R2": cv_r2,
            "Leakage_Effect": cv_r2 - mean_scaff_r2,
        })

    scaffold_df = pd.DataFrame(results).sort_values("Scaffold_R2_Mean", ascending=False).reset_index(drop=True)
    scaffold_df.to_csv("Scaffold_Split_Results.csv", index=False)
    print("\nScaffold-Split Performance Summary:")
    print(scaffold_df.to_string(index=False))
    return scaffold_df


# ---------------------------------------------------------------------------
# Step 3 — Select the overall best model using BOTH CV schemes
# ---------------------------------------------------------------------------
def select_best_model(cv_summary, scaffold_df):
    """
    Ranks every model on Test_R2_Mean (10-fold stratified CV, optimistic -
    same scaffolds can appear in train and val) AND Scaffold_R2_Mean
    (5-fold GroupKFold, harder - val scaffolds are never seen in train).

    The winner is the model with the best AVERAGE rank across both
    schemes, tie-broken by the higher scaffold-split R2 (the harder,
    more decision-relevant test for prospective use on new chemotypes).
    """
    merged = cv_summary[["Model", "Test_R2_Mean"]].merge(
        scaffold_df[["Model", "Scaffold_R2_Mean"]], on="Model")

    merged["CV_Rank"] = merged["Test_R2_Mean"].rank(ascending=False)
    merged["Scaffold_Rank"] = merged["Scaffold_R2_Mean"].rank(ascending=False)
    merged["Avg_Rank"] = (merged["CV_Rank"] + merged["Scaffold_Rank"]) / 2

    merged = merged.sort_values(
        ["Avg_Rank", "Scaffold_R2_Mean"], ascending=[True, False]
    ).reset_index(drop=True)

    merged.to_csv("Model_Selection_Summary.csv", index=False)

    print("\n=== Model Selection (10-fold CV + Scaffold-Split CV combined) ===")
    print(merged.to_string(index=False))

    best_name = merged.iloc[0]["Model"]
    print(f"\nSelected overall best model: {best_name}")
    return best_name, merged


# ---------------------------------------------------------------------------
# Step 4 — Generic out-of-fold predictions (+ exact OOF SHAP for tree models)
# ---------------------------------------------------------------------------
def run_oof_predictions(X, y, model_template, model_name, n_splits=10, random_state=RANDOM_STATE):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    y_binned = pd.qcut(y, q=10, labels=False, duplicates="drop")

    oof_preds = np.zeros(len(y))
    is_tree = isinstance(final_estimator(model_template), TREE_MODELS)
    oof_shap_matrix = np.zeros(X.shape) if is_tree else None

    print(f"\n=== Generating Out-of-Fold Predictions ({model_name}, {n_splits} folds) ===")
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y_binned), start=1):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train = y.iloc[train_idx]

        m = clone(model_template)
        m.fit(X_train, y_train)
        oof_preds[val_idx] = m.predict(X_val)

        if is_tree:
            explainer = shap.TreeExplainer(m)
            oof_shap_matrix[val_idx, :] = explainer.shap_values(X_val)

        print(f"  Processed Fold {fold}/{n_splits}")

    oof_r2 = r2_score(y, oof_preds)
    oof_rmse = np.sqrt(np.mean((y.values - oof_preds) ** 2))
    print(f"  {model_name} OOF R\u00b2 = {oof_r2:.3f}, RMSE = {oof_rmse:.3f}")

    pd.DataFrame({
        "y_true": y.values,
        "y_pred_oof": oof_preds,
        "residual": y.values - oof_preds,
    }).to_csv(f"{model_name}_OOF_Predictions.csv", index=False)
    print(f"  Saved {model_name}_OOF_Predictions.csv")

    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 200, "font.size": 12,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })
    fig, ax = plt.subplots(figsize=(7.5, 7))
    hb = ax.hexbin(y, oof_preds, gridsize=45, cmap="viridis", mincnt=1)
    lims = [min(y.min(), oof_preds.min()), max(y.max(), oof_preds.max())]
    ax.plot(lims, lims, "r--", linewidth=2, label="Ideal (y = x)")
    ax.set_xlabel("Experimental pIC50")
    ax.set_ylabel("Predicted pIC50 (out-of-fold)")
    ax.set_title(f"{model_name} Out-of-Fold Predictions (density)")
    ax.text(0.05, 0.92, f"R\u00b2 = {oof_r2:.3f}\nRMSE = {oof_rmse:.3f}",
            transform=ax.transAxes, fontsize=12, va="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="grey"))
    ax.legend(loc="lower right", frameon=False)
    cbar = fig.colorbar(hb, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Compound count")
    plt.tight_layout()
    plt.savefig(f"{model_name}_OOF_Scatter_Hexbin.png")
    plt.close()
    print(f"  Saved {model_name}_OOF_Scatter_Hexbin.png")

    return oof_r2, oof_shap_matrix


# ---------------------------------------------------------------------------
# Step 5 — SHAP analysis for the winning model
# ---------------------------------------------------------------------------
def run_shap_analysis(X, y, model_template, model_name, oof_shap_matrix,
                       random_state=RANDOM_STATE):
    if oof_shap_matrix is not None:
        print(f"\n=== SHAP Analysis for {model_name} (exact, out-of-fold via TreeExplainer) ===")
        shap_matrix = oof_shap_matrix
        X_explained = X
    else:
        print(f"\n=== SHAP Analysis for {model_name} (model-agnostic, single train/test split) ===")
        print(f"  {model_name} has no fast exact SHAP explainer, so this uses "
              f"shap.Explainer's Permutation backend on a capped sample "
              f"(background={SHAP_MAX_BACKGROUND}, explained={SHAP_MAX_EXPLAIN}) "
              f"instead of a full out-of-fold pass, to keep runtime reasonable.")

        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=random_state)

        m = clone(model_template)
        m.fit(X_tr, y_tr)

        background = shap.sample(X_tr, min(SHAP_MAX_BACKGROUND, len(X_tr)), random_state=random_state)
        X_explained = X_te.sample(min(SHAP_MAX_EXPLAIN, len(X_te)), random_state=random_state)

        explainer = shap.Explainer(m.predict, background)
        shap_matrix = explainer(X_explained).values

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_matrix, X_explained, plot_type="bar", max_display=20, show=False)
    plt.title(f"{model_name} Global Feature Importance (Mean |SHAP|)", fontsize=12)
    plt.tight_layout()
    plt.savefig(f"{model_name}_Global_SHAP_Bar.png", dpi=300)
    plt.close()

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_matrix, X_explained, max_display=20, show=False)
    plt.title(f"{model_name} Descriptor Impact on pIC50 (Beeswarm)", fontsize=12)
    plt.tight_layout()
    plt.savefig(f"{model_name}_Global_SHAP_Beeswarm.png", dpi=300)
    plt.close()

    shap_importance = (
        pd.DataFrame({
            "Descriptor": X_explained.columns,
            "Mean_Absolute_SHAP": np.abs(shap_matrix).mean(axis=0),
        })
        .sort_values("Mean_Absolute_SHAP", ascending=False)
        .reset_index(drop=True)
    )
    shap_importance.to_csv(f"{model_name}_Global_SHAP_Importance.csv", index=False)
    print(f"  Saved {model_name}_Global_SHAP_Bar.png, {model_name}_Global_SHAP_Beeswarm.png, "
          f"{model_name}_Global_SHAP_Importance.csv")


# ---------------------------------------------------------------------------
# Step 6 — OECD Y-Randomization Control
# ---------------------------------------------------------------------------
def y_randomization_check(X, y, best_model_template, best_name, n_shuffles=3):
    print(f"\n=== Y-Randomization Control ({best_name}, {n_shuffles} shuffles) ===")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)

    real_model = clone(best_model_template)
    real_model.fit(X_tr, y_tr)
    real_r2 = r2_score(y_te, real_model.predict(X_te))
    print(f"  Real-label R2: {real_r2:.3f}")

    scrambled_r2s = []
    rng = np.random.RandomState(RANDOM_STATE)
    for i in range(n_shuffles):
        y_tr_shuffled = y_tr.sample(frac=1.0, random_state=rng.randint(0, 1_000_000)).values
        model = clone(best_model_template)
        model.fit(X_tr, y_tr_shuffled)
        r2 = r2_score(y_te, model.predict(X_te))
        scrambled_r2s.append(r2)
        print(f"  Shuffle {i + 1}/{n_shuffles}: R2 = {r2:.3f}")

    mean_scrambled = np.mean(scrambled_r2s)
    print(f"  Mean scrambled-label R2: {mean_scrambled:.3f}")

    pd.DataFrame([{
        "Model": best_name, "Real_R2": real_r2,
        "Scrambled_R2_Mean": mean_scrambled,
        "Scrambled_R2_All": scrambled_r2s,
    }]).to_csv("Y_Randomization_Result.csv", index=False)


# ---------------------------------------------------------------------------
# Main Execution
# ---------------------------------------------------------------------------
def main():
    X, y, smiles = load_data("Descriptors_EGFR_reduced.csv")
    print(f"Loaded {X.shape[0]} compounds x {X.shape[1]} descriptors\n")

    # 1. Stratified 10-Fold CV
    metrics_summary, models = evaluate_baseline_models(X, y)
    print("\nStratified CV Metrics Summary:\n")
    print(metrics_summary.to_string(index=False))

    # 2. 5-Fold GroupKFold Scaffold Check on ALL Models
    scaffold_df = run_scaffold_checks(X, y, smiles, models, metrics_summary)
    if scaffold_df is None:
        raise RuntimeError(
            "Scaffold check requires a Smiles column - cannot select the "
            "overall best model without it."
        )

    # 3. Pick the overall winner using BOTH CV schemes
    best_name, selection_df = select_best_model(metrics_summary, scaffold_df)
    best_model_template = models[best_name]

    # 4. Out-of-fold predictions for the winner (+ exact OOF SHAP if tree-based)
    oof_r2, oof_shap_matrix = run_oof_predictions(X, y, best_model_template, best_name)

    # 5. SHAP explanation for the winner
    run_shap_analysis(X, y, best_model_template, best_name, oof_shap_matrix)

    # 6. Y-Randomization on the winning model
    y_randomization_check(X, y, best_model_template, best_name, n_shuffles=3)

    print("\n--- Pipeline Execution Completed Successfully ---")


if __name__ == "__main__":
    main()
