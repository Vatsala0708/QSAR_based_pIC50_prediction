"""
06_predict_from_smiles.py
EGFR (CHEMBL203) QSAR - inference on arbitrary SMILES

Takes raw SMILES -> standardizes them the same way 01_data_preprocessing.py did
-> computes the SAME reduced descriptor set 02_descriptor_calculation.py produced
-> predicts pIC50 with the winning model from 03_model_training.py
-> converts to IC50 (nM) and flags applicability-domain status (leverage, 05).

Three correctness details this script is careful about, because getting any of
them wrong silently produces plausible-looking garbage:

 1. STANDARDIZATION. Script 01 ran FragmentParent + Uncharger + canonical
    SMILES before descriptors were ever calculated. New SMILES must go through
    the identical funnel, otherwise a salt form or a drawn-charged input lands
    in a different region of descriptor space than anything the model saw.

 2. THE log1p TRANSFORM. Script 02 Step 4.5 log1p-transformed every descriptor
    with |skew| > 3, and then saved the ALREADY-TRANSFORMED values. So the list
    of transformed columns cannot be recovered by re-running the skew test on
    Descriptors_EGFR_reduced.csv (that data is post-transform). This script
    recovers the list empirically: it re-computes raw descriptors for a sample
    of training SMILES and checks, per column, whether the stored value equals
    the raw value or log1p(raw value). Verified rather than assumed.

 3. NO REFIT-ON-EVERYTHING SHORTCUT WITHOUT SAYING SO. Script 03 only ever
    cross-validates; it never persists a fitted estimator. This script fits the
    winning model once on the full dataset (that IS the right production model),
    caches it to disk, and reports the CV numbers alongside so you don't mistake
    the fitted model's training fit for its expected accuracy.

Inputs (same directory):
    Descriptors_EGFR_reduced.csv        <- 02
    Model_Selection_Summary.csv         <- 03 (falls back to Scaffold_Split_Results.csv)

Outputs:
    Final_Model_<name>.joblib           (cached fitted model + featurization metadata)
    Predictions_New_Compounds.csv

Usage:
    python 06_predict_from_smiles.py                  # runs the built-in test panel
    python 06_predict_from_smiles.py my_smiles.csv    # a CSV with a 'Smiles' column
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.ML.Descriptors.MoleculeDescriptors import MolecularDescriptorCalculator
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

RDLogger.DisableLog("rdApp.*")

RANDOM_STATE = 42
N_JOBS = 4
DESCRIPTORS_PATH = "Descriptors_EGFR_reduced.csv"
N_TRANSFORM_PROBE = 300     # training rows re-computed to recover the log1p list


# ===========================================================================
# Test panel: known EGFR inhibitors, off-target controls, and novel analogs
# ===========================================================================
TEST_PANEL = [
    # --- Approved EGFR inhibitors (expected: strongly active, pIC50 ~7-9) ---
    ("Erlotinib",      "COCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC"),
    ("Gefitinib",      "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"),
    ("Lapatinib",      "CS(=O)(=O)CCNCc1ccc(-c2ccc3ncnc(Nc4ccc(OCc5cccc(F)c5)c(Cl)c4)c3c2)o1"),
    ("Afatinib",       "CN(C)C/C=C/C(=O)Nc1cc2c(Nc3ccc(F)c(Cl)c3)ncnc2cc1O[C@H]1CCOC1"),
    ("Osimertinib",    "COc1cc(N(C)CCN(C)C)c(NC(=O)C=C)cc1Nc1nccc(-c2cn(C)c3ccccc23)n1"),
    ("Neratinib",      "CCOc1cc2ncc(C#N)c(Nc3ccc(OCc4ccccn4)c(Cl)c3)c2cc1NC(=O)/C=C/CN(C)C"),

    # --- Off-target / inactive controls (expected: weak, low pIC50) ---
    ("Aspirin",        "CC(=O)Oc1ccccc1C(=O)O"),
    ("Caffeine",       "Cn1c(=O)c2c(ncn2C)n(C)c1=O"),
    ("Ibuprofen",      "CC(C)Cc1ccc(cc1)C(C)C(=O)O"),
    ("Paracetamol",    "CC(=O)Nc1ccc(O)cc1"),
    ("Sorafenib",      "CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1"),

    # --- Novel 4-anilinoquinazoline analogs (not marketed drugs) ---
    ("Novel_analog_1", "COCCOc1cc2ncnc(Nc3ccc(Br)cc3)c2cc1OCCOC"),
    ("Novel_analog_2", "COc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCN1CCN(C)CC1"),
    ("Novel_analog_3", "COc1cc2ncnc(Nc3ccc(SC)cc3F)c2cc1OCC1CC1"),
    ("Novel_analog_4", "C=CC(=O)Nc1cccc(Nc2ncnc3cc(OC)c(OC)cc23)c1"),
]


# ---------------------------------------------------------------------------
# Model zoo -- hyperparameters must match 03_model_training.py exactly
# ---------------------------------------------------------------------------
def build_models(random_state=RANDOM_STATE):
    return {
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


def resolve_best_model_name():
    """Read the winner from 03's audit trail rather than hardcoding it."""
    if Path("Model_Selection_Summary.csv").exists():
        df = pd.read_csv("Model_Selection_Summary.csv")
        for flag in ("Selected", "Is_Best", "Best", "Winner"):
            if flag in df.columns:
                hits = df[df[flag].astype(str).str.lower().isin(["true", "1", "yes"])]
                if len(hits):
                    return str(hits.iloc[0]["Model"]), "Model_Selection_Summary.csv"
        for rank_col in ("Average_Rank", "Avg_Rank", "Mean_Rank", "Rank"):
            if rank_col in df.columns:
                return str(df.sort_values(rank_col).iloc[0]["Model"]), "Model_Selection_Summary.csv"
        return str(df.iloc[0]["Model"]), "Model_Selection_Summary.csv"

    if Path("Scaffold_Split_Results.csv").exists():
        df = pd.read_csv("Scaffold_Split_Results.csv")
        df = df.sort_values("Scaffold_R2_Mean", ascending=False)
        return str(df.iloc[0]["Model"]), "Scaffold_Split_Results.csv"

    print("  WARNING: no model-selection file found; defaulting to XGBoost.")
    return "XGBoost", "default"


# ---------------------------------------------------------------------------
# Featurization -- must mirror 01 (standardization) and 02 (descriptors)
# ---------------------------------------------------------------------------
_ALL_DESC_NAMES = [d[0] for d in Descriptors._descList]
_CALC = MolecularDescriptorCalculator(_ALL_DESC_NAMES)


def standardize(smi):
    """Identical to 01_data_preprocessing.py Step 9."""
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        mol = rdMolStandardize.FragmentParent(mol)
        mol = rdMolStandardize.Uncharger().uncharge(mol)
        return Chem.MolToSmiles(mol)
    except Exception:
        return None


def raw_descriptors(smiles_list):
    """Full untransformed RDKit 2D descriptor matrix (02 Step 1)."""
    rows = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi) if smi is not None else None
        if mol is None:
            rows.append([np.nan] * len(_ALL_DESC_NAMES))
            continue
        try:
            rows.append(list(_CALC.CalcDescriptors(mol)))
        except Exception:
            rows.append([np.nan] * len(_ALL_DESC_NAMES))
    df = pd.DataFrame(rows, columns=_ALL_DESC_NAMES)
    return df.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)


def recover_logged_columns(train_df, feature_names, n_probe=N_TRANSFORM_PROBE):
    """
    Recover which descriptors 02 Step 4.5 log1p-transformed, by re-computing
    raw descriptors for a sample of training compounds and testing, per column,
    whether the stored value matches raw or log1p(raw).
    """
    probe = train_df.sample(min(n_probe, len(train_df)), random_state=0)
    raw = raw_descriptors(probe["Smiles"].tolist())

    logged, plain, ambiguous = [], [], []
    for col in feature_names:
        stored = probe[col].to_numpy(dtype=float)
        r = raw[col].to_numpy(dtype=float)
        ok = np.isfinite(stored) & np.isfinite(r)
        if ok.sum() < 10:
            ambiguous.append(col)
            continue
        if np.allclose(stored[ok], r[ok], rtol=1e-4, atol=1e-6):
            plain.append(col)
        elif (r[ok] >= 0).all() and np.allclose(stored[ok], np.log1p(r[ok]), rtol=1e-4, atol=1e-6):
            logged.append(col)
        else:
            ambiguous.append(col)

    print(f"  Transform audit on {len(probe)} training compounds: "
          f"{len(plain)} untransformed, {len(logged)} log1p-transformed, "
          f"{len(ambiguous)} ambiguous")
    if ambiguous:
        print(f"  WARNING: could not verify the transform for {len(ambiguous)} "
              f"descriptor(s): {ambiguous[:8]}{' ...' if len(ambiguous) > 8 else ''}")
        print("           These are left untransformed. If the count is large, "
              "re-run 02 and persist the logged-column list explicitly.")
    return logged


def featurize(smiles_list, feature_names, logged_columns):
    """Standardized SMILES -> model-ready feature matrix, column-aligned."""
    std = [standardize(s) for s in smiles_list]
    raw = raw_descriptors(std)
    X = raw.reindex(columns=feature_names)
    for col in logged_columns:
        vals = X[col].to_numpy(dtype=float)
        with np.errstate(invalid="ignore"):
            X[col] = np.where(vals >= 0, np.log1p(vals), np.nan)
    return std, X


# ---------------------------------------------------------------------------
# Fit (or load) the production model
# ---------------------------------------------------------------------------
def get_bundle(descriptors_path=DESCRIPTORS_PATH):
    best_name, source = resolve_best_model_name()
    cache = Path(f"Final_Model_{best_name}.joblib")

    if cache.exists():
        print(f"[Model] Loading cached fitted model from {cache}")
        bundle = joblib.load(cache)
        print(f"  Model: {bundle['model_name']} "
              f"({len(bundle['feature_names'])} descriptors, "
              f"n_train = {bundle['n_train']})\n")
        return bundle

    print(f"[Model] Winning model = {best_name} (read from {source})")
    train_df = pd.read_csv(descriptors_path)
    feature_names = [c for c in train_df.columns if c not in ("Smiles", "pIC50")]
    X = train_df[feature_names]
    y = train_df["pIC50"]
    print(f"  Training set: {X.shape[0]} compounds x {X.shape[1]} descriptors")

    print("  Recovering the log1p transform list from 02...")
    logged_columns = recover_logged_columns(train_df, feature_names)

    print(f"  Fitting {best_name} on the FULL dataset (no held-out split -- "
          f"trust the CV numbers from 03, not this fit)...")
    model = build_models()[best_name]
    model.fit(X, y)

    # Applicability-domain reference: standardization params + hat matrix core
    mu = X.mean()
    sigma = X.std(ddof=0).replace(0, 1)
    Xs = ((X - mu) / sigma).values
    XtX_pinv = np.linalg.pinv(Xs.T @ Xs)
    n, p = X.shape
    h_star = 3 * (p + 1) / n
    print(f"  Applicability domain: critical leverage h* = {h_star:.4f}")

    bundle = {
        "model": model,
        "model_name": best_name,
        "feature_names": feature_names,
        "logged_columns": logged_columns,
        "mu": mu, "sigma": sigma,
        "XtX_pinv": XtX_pinv, "h_star": h_star,
        "n_train": n,
        "train_smiles": set(train_df["Smiles"].astype(str)),
        "train_pIC50": dict(zip(train_df["Smiles"].astype(str), y)),
    }
    joblib.dump(bundle, cache)
    print(f"  Saved {cache}\n")
    return bundle


def leverage_of(X, bundle):
    Xs = ((X - bundle["mu"]) / bundle["sigma"]).values
    return np.einsum("ij,jk,ik->i", Xs, bundle["XtX_pinv"], Xs)


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
def predict(names, smiles_list, bundle):
    std_smiles, X = featurize(smiles_list, bundle["feature_names"], bundle["logged_columns"])

    failed = X.isna().any(axis=1) | pd.isna(pd.Series(std_smiles))
    X_filled = X.fillna(0.0)   # placeholder rows; masked out below

    pred = bundle["model"].predict(X_filled)
    lev = leverage_of(X_filled, bundle)

    in_train = [s in bundle["train_smiles"] if s is not None else False for s in std_smiles]
    known = [bundle["train_pIC50"].get(s, np.nan) if s is not None else np.nan
             for s in std_smiles]

    out = pd.DataFrame({
        "Name": names,
        "Input_Smiles": smiles_list,
        "Standardized_Smiles": std_smiles,
        "Predicted_pIC50": np.where(failed, np.nan, pred),
        "Predicted_IC50_nM": np.where(failed, np.nan, 10 ** (9 - pred)),
        "Leverage": np.where(failed, np.nan, lev),
        "Outside_AD": np.where(failed, True, lev > bundle["h_star"]),
        "In_Training_Set": in_train,
        "Experimental_pIC50": known,
        "Featurization_Failed": failed.values,
    })
    out["Error_vs_Experimental"] = out["Predicted_pIC50"] - out["Experimental_pIC50"]
    return out


def format_ic50(nm):
    if not np.isfinite(nm):
        return "n/a"
    if nm >= 1e6:
        return f"{nm / 1e6:,.1f} mM"
    if nm >= 1e3:
        return f"{nm / 1e3:,.2f} uM"
    return f"{nm:,.1f} nM"


def report(df, bundle):
    print("=" * 100)
    print(f"PREDICTIONS ({bundle['model_name']}, trained on {bundle['n_train']} compounds)")
    print("=" * 100)
    header = (f"{'Compound':<16}{'pIC50':>8}{'IC50':>13}{'Leverage':>11}"
              f"{'AD':>7}{'In train?':>11}{'Exp pIC50':>11}{'Error':>9}")
    print(header)
    print("-" * len(header))
    for _, r in df.iterrows():
        if r["Featurization_Failed"]:
            print(f"{r['Name']:<16}{'FAILED (could not parse/featurize)':>40}")
            continue
        exp = f"{r['Experimental_pIC50']:.2f}" if np.isfinite(r["Experimental_pIC50"]) else "-"
        err = f"{r['Error_vs_Experimental']:+.2f}" if np.isfinite(r["Error_vs_Experimental"]) else "-"
        print(f"{r['Name']:<16}"
              f"{r['Predicted_pIC50']:>8.2f}"
              f"{format_ic50(r['Predicted_IC50_nM']):>13}"
              f"{r['Leverage']:>11.4f}"
              f"{('OUT' if r['Outside_AD'] else 'in'):>7}"
              f"{('YES' if r['In_Training_Set'] else 'no'):>11}"
              f"{exp:>11}{err:>9}")

    n_in_train = int(df["In_Training_Set"].sum())
    print("-" * len(header))
    print(f"h* = {bundle['h_star']:.4f}  |  {int(df['Outside_AD'].sum())}/{len(df)} "
          f"outside the applicability domain  |  {n_in_train}/{len(df)} already in the "
          f"training set")
    if n_in_train:
        print("\nNOTE: compounds marked 'In train? YES' were part of model training. Their")
        print("      agreement with experiment is memorization, NOT predictive performance.")
        print("      Judge the model on the OOF/scaffold numbers from 03 and on the novel")
        print("      compounds below the training set.")
    print()


def main():
    if len(sys.argv) > 1:
        user_df = pd.read_csv(sys.argv[1])
        if "Smiles" not in user_df.columns:
            sys.exit("Input CSV must contain a 'Smiles' column.")
        names = (user_df["Name"] if "Name" in user_df.columns
                 else pd.Series([f"cmpd_{i+1}" for i in range(len(user_df))])).tolist()
        smiles = user_df["Smiles"].tolist()
    else:
        names = [n for n, _ in TEST_PANEL]
        smiles = [s for _, s in TEST_PANEL]

    bundle = get_bundle()
    results = predict(names, smiles, bundle)
    report(results, bundle)

    results.to_csv("Predictions_New_Compounds.csv", index=False)
    print("Saved Predictions_New_Compounds.csv")


if __name__ == "__main__":
    main()
