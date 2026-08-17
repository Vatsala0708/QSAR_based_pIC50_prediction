"""
02_descriptor_calculation.py
EGFR (CHEMBL203) molecular descriptor calculation using standard RDKit
2D descriptors .

Cleaned_EGFR.csv (Smiles, pIC50, n_sources)
    -> EDA plots (png)
    -> Descriptors_EGFR.csv          (all RDKit 2D descriptors + pIC50)
    -> Descriptors_EGFR_reduced.csv  (correlation-pruned)
    -> Descriptor_Correlation_Heatmap.png   (full set, unlabeled, |r|)
    -> Correlation_Matrix_Labeled.png       (top-N + pIC50, signed, labeled)

"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Descriptors.MoleculeDescriptors import MolecularDescriptorCalculator
from sklearn.decomposition import PCA

RDLogger.DisableLog("rdApp.*")

CORR_THRESHOLD = 0.90   # drop one member of any descriptor pair above this |r|
TOP_N_LABELED = 100      # descriptors shown in the labeled heatmap (+ pIC50)
ACTIVE_PIC50 = 7.0        # IC50 <= 100 nM, used only for the EDA cutoff line

# ---------------------------------------------------------------------------
# Step 0 — Load the cleaned dataset
# ---------------------------------------------------------------------------
df = pd.read_csv("Cleaned_EGFR.csv")
print(f"[Step 0] Loaded Cleaned_EGFR.csv -> {df.shape[0]} compounds\n")

df["mol"] = df["Smiles"].apply(Chem.MolFromSmiles)
before = df.shape[0]
df = df[df["mol"].notna()].reset_index(drop=True)
print(f"[Step 0] Parsed SMILES to RDKit mols -> {before} to {df.shape[0]} rows "
      f"({before - df.shape[0]} failed to parse)\n")

# ---------------------------------------------------------------------------
# Step 1 — Calculate the full standard RDKit 2D descriptor set
# ---------------------------------------------------------------------------
descriptor_names_all = [d[0] for d in Descriptors._descList]
rdkit_calc = MolecularDescriptorCalculator(descriptor_names_all)
print(f"[Step 1] Calculating {len(descriptor_names_all)} standard RDKit 2D descriptors "
      f"across {df.shape[0]} compounds...")

def safe_calc(mol):
    try:
        return rdkit_calc.CalcDescriptors(mol)
    except Exception:
        return [np.nan] * len(descriptor_names_all)

desc_rows = [safe_calc(m) for m in df["mol"]]
desc_df = pd.DataFrame(desc_rows, columns=descriptor_names_all)
print(f"[Step 1] Done -> Calculated raw descriptor matrix: {desc_df.shape}\n")

# ---------------------------------------------------------------------------
# Step 2 — Cast to numeric types
# ---------------------------------------------------------------------------
print("[Step 2] Casting descriptor matrix to numeric types...")
desc_df = desc_df.apply(pd.to_numeric, errors="coerce")

full = pd.concat([df[["Smiles", "pIC50"]].reset_index(drop=True), desc_df], axis=1)

before_rows = full.shape[0]
descriptor_names = list(desc_df.columns)
full = full.dropna(subset=descriptor_names, how="all")
print(f"[Step 2] Dropped rows with completely failed descriptor calculation "
      f"-> {before_rows} to {full.shape[0]} rows\n")

# ---------------------------------------------------------------------------
# Step 3 — Replace infinities with NaN, then drop columns with missing values
# ---------------------------------------------------------------------------
full[descriptor_names] = full[descriptor_names].replace([np.inf, -np.inf], np.nan)

before_cols = len(descriptor_names)
cols_with_na = full[descriptor_names].columns[full[descriptor_names].isna().any()].tolist()
descriptor_names = [c for c in descriptor_names if c not in cols_with_na]

print(f"[Step 3] Removed descriptor columns containing any missing/infinite values "
      f"-> {before_cols} to {len(descriptor_names)} descriptors "
      f"({len(cols_with_na)} removed)\n")

# ---------------------------------------------------------------------------
# Step 4 — Remove constant (zero-variance) descriptor columns
# ---------------------------------------------------------------------------
before_cols = len(descriptor_names)
variances = full[descriptor_names].var()
constant_cols = variances[variances == 0].index.tolist()
descriptor_names = [c for c in descriptor_names if c not in constant_cols]

print(f"[Step 4] Removed constant (zero-variance) descriptor columns "
      f"-> {before_cols} to {len(descriptor_names)} descriptors "
      f"({len(constant_cols)} removed)\n")

# ---------------------------------------------------------------------------
# Step 4.5 — Log-transform heavy-tailed descriptors
# RDKit's descriptor set still includes a few combinatorially-scaled
# indices (e.g. Ipc, Chi-type, BalabanJ-adjacent counts) that can blow up
# for larger/more branched molecules. Detect
# generically via skew rather than hardcoding a descriptor name.
# ---------------------------------------------------------------------------
skew = full[descriptor_names].skew()
heavy_tailed = skew[skew.abs() > 3].index.tolist()
n_logged = 0
for col in heavy_tailed:
    if (full[col] >= 0).all():
        full[col] = np.log1p(full[col])
        n_logged += 1

print(f"[Step 4.5] Detected {len(heavy_tailed)} heavy-tailed descriptors "
      f"(|skew| > 3); log1p-transformed {n_logged} of them "
      f"(rest contained negative values and were left as-is)\n")

# ---------------------------------------------------------------------------
# Step 5 — Save full (unpruned) RDKit descriptor matrix
# ---------------------------------------------------------------------------
final = full[["Smiles", "pIC50"] + descriptor_names].reset_index(drop=True)
final.to_csv("Descriptors_EGFR.csv", index=False)
print(f"[Step 5] Saved Descriptors_EGFR.csv (full, unpruned RDKit set)\n")

# ---------------------------------------------------------------------------
# Step 6a — Full unlabeled |r| heatmap (quick collinearity overview)
# ---------------------------------------------------------------------------
print(f"[Step 6a] Calculating correlation matrix across {len(descriptor_names)} descriptors...")
corr_matrix = final[descriptor_names].corr().abs()

plt.figure(figsize=(14, 12))
plt.imshow(corr_matrix, cmap="coolwarm", vmin=0, vmax=1)
plt.colorbar(label="|Pearson r|")
plt.title(f"RDKit Descriptor Correlation Heatmap ({len(descriptor_names)} descriptors)")
plt.tight_layout()
plt.savefig("Descriptor_Correlation_Heatmap.png", dpi=150)
plt.close()
print(f"[Step 6a] Saved Descriptor_Correlation_Heatmap.png")

upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
to_drop = [col for col in upper.columns if any(upper[col] > CORR_THRESHOLD)]
n_pairs_over_threshold = int((upper > CORR_THRESHOLD).sum().sum())

reduced_descriptor_names = [c for c in descriptor_names if c not in to_drop]
reduced = final[["Smiles", "pIC50"] + reduced_descriptor_names]
reduced.to_csv("Descriptors_EGFR_reduced.csv", index=False)

print(f"[Step 6a] {n_pairs_over_threshold} descriptor pairs exceeded |r| > {CORR_THRESHOLD}")
print(f"[Step 6a] Pruned descriptors -> {len(descriptor_names)} to "
      f"{len(reduced_descriptor_names)} descriptors ({len(to_drop)} removed)")
print(f"[Step 6a] Saved Descriptors_EGFR_reduced.csv\n")

# ---------------------------------------------------------------------------
# Step 6b — Labeled, signed correlation matrix: top-N descriptors by
# |correlation with pIC50|, PLUS pIC50 itself
# ---------------------------------------------------------------------------
print(f"[Step 6b] Building labeled correlation matrix "
      f"(top {TOP_N_LABELED} descriptors by |corr with pIC50| + pIC50)...")

X = final[descriptor_names]
y = final["pIC50"]
target_corr = X.corrwith(y).abs().sort_values(ascending=False)
top_descriptors = target_corr.head(TOP_N_LABELED).index.tolist()

subset = pd.concat([X[top_descriptors], y.rename("pIC50")], axis=1)
corr_signed = subset.corr()

n = corr_signed.shape[0]
fig, ax = plt.subplots(figsize=(max(9, n * 0.28), max(8, n * 0.28)))
im = ax.imshow(corr_signed, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(n))
ax.set_yticks(range(n))
ax.set_xticklabels(corr_signed.columns, rotation=90, fontsize=4)
ax.set_yticklabels(corr_signed.columns, fontsize=4)
ax.set_title("Correlation Matrix")
cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
plt.tight_layout()
plt.savefig("Correlation_Matrix_Labeled.png", dpi=200)
plt.close()
print(f"[Step 6b] Saved Correlation_Matrix_Labeled.png (last row/col = pIC50)\n")

# ===========================================================================
# EDA
# ===========================================================================
print("[EDA] Generating exploratory plots...")

df_eda = full.copy()
df_eda["Ro5_Violations"] = (
    (df_eda.get("MolWt", pd.Series(0, index=df_eda.index)) > 500).astype(int)
    + (df_eda.get("MolLogP", pd.Series(0, index=df_eda.index)) > 5).astype(int)
    + (df_eda.get("NumHDonors", pd.Series(0, index=df_eda.index)) > 5).astype(int)
    + (df_eda.get("NumHAcceptors", pd.Series(0, index=df_eda.index)) > 10).astype(int)
)
mol_lookup = dict(zip(df["Smiles"], df["mol"]))
df_eda["mol"] = df_eda["Smiles"].map(mol_lookup)

def murcko(m):
    try:
        s = MurckoScaffold.GetScaffoldForMol(m)
        cs = Chem.MolToSmiles(s)
        return cs if cs else "(acyclic)"
    except Exception:
        return "(error)"

df_eda["Scaffold"] = df_eda["mol"].apply(murcko)

# 1. pIC50 distribution
plt.figure(figsize=(7, 5))
plt.hist(df_eda["pIC50"], bins=40, color="#3b7dd8", edgecolor="white")
plt.axvline(ACTIVE_PIC50, color="crimson", ls="--", label=f"active cutoff (pIC50={ACTIVE_PIC50})")
plt.xlabel("pIC50"); plt.ylabel("Compound count")
plt.title(f"Distribution of pIC50 (EGFR, n={len(df_eda)})")
plt.legend(); plt.tight_layout()
plt.savefig("eda_01_pIC50_distribution.png", dpi=150); plt.close()

# 2. Molecular weight distribution
if "MolWt" in df_eda.columns:
    plt.figure(figsize=(7, 5))
    plt.hist(df_eda["MolWt"], bins=40, color="#6c5ce7", edgecolor="white")
    plt.xlabel("Molecular Weight (Da)"); plt.ylabel("Compound count")
    plt.title("Molecular Weight Distribution")
    plt.tight_layout(); plt.savefig("eda_02_molwt_distribution.png", dpi=150); plt.close()

# 3. LogP distribution
if "MolLogP" in df_eda.columns:
    plt.figure(figsize=(7, 5))
    plt.hist(df_eda["MolLogP"], bins=40, color="#00b894", edgecolor="white")
    plt.xlabel("LogP"); plt.ylabel("Compound count")
    plt.title("LogP Distribution")
    plt.tight_layout(); plt.savefig("eda_03_logp_distribution.png", dpi=150); plt.close()

# 4. MW vs pIC50 and LogP vs pIC50 scatter
if "MolWt" in df_eda.columns and "MolLogP" in df_eda.columns:
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ax[0].scatter(df_eda["MolWt"], df_eda["pIC50"], s=6, alpha=0.4, color="#3b7dd8")
    ax[0].set(xlabel="Molecular Weight (Da)", ylabel="pIC50", title="MolWt vs pIC50")
    ax[1].scatter(df_eda["MolLogP"], df_eda["pIC50"], s=6, alpha=0.4, color="#00b894")
    ax[1].set(xlabel="LogP", ylabel="pIC50", title="LogP vs pIC50")
    plt.tight_layout(); plt.savefig("eda_04_mw_logp_vs_pIC50.png", dpi=150); plt.close()

# 5. Lipinski Ro5 compliance bar chart
plt.figure(figsize=(7, 5))
counts = df_eda["Ro5_Violations"].value_counts().sort_index()
plt.bar(counts.index.astype(str), counts.values, color="#e17055")
plt.xlabel("Number of Lipinski Ro5 Violations"); plt.ylabel("Compound count")
plt.title("Lipinski Rule-of-Five Compliance")
plt.tight_layout(); plt.savefig("eda_05_lipinski_ro5.png", dpi=150); plt.close()

# 6. Top 15 Murcko scaffolds
top_scaf = df_eda["Scaffold"].value_counts().head(15)
plt.figure(figsize=(9, 6))
plt.barh([s[:35] + ("..." if len(s) > 35 else "") for s in top_scaf.index[::-1]],
         top_scaf.values[::-1], color="#6c5ce7")
plt.xlabel("Compound count"); plt.title("Top 15 Murcko Scaffolds")
plt.tight_layout(); plt.savefig("eda_06_top_scaffolds.png", dpi=150); plt.close()

# 7. Chemical space: PCA of the (reduced) descriptor matrix, colored by pIC50
pca = PCA(n_components=2, random_state=42)
emb = pca.fit_transform(reduced[reduced_descriptor_names].fillna(0))
plt.figure(figsize=(7.5, 6))
sc = plt.scatter(emb[:, 0], emb[:, 1], c=reduced["pIC50"], cmap="viridis", s=8, alpha=0.6)
plt.colorbar(sc, label="pIC50")
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
plt.title("Chemical Space (RDKit Descriptor PCA) coloured by potency")
plt.tight_layout(); plt.savefig("eda_07_chemical_space_pca.png", dpi=150); plt.close()

# 8. n_sources distribution (replicate depth / data-confidence view)
if "n_sources" in df.columns:
    ns = df.set_index("Smiles").loc[df_eda["Smiles"], "n_sources"]
    plt.figure(figsize=(7, 5))
    plt.hist(ns, bins=range(1, int(ns.max()) + 2), color="#fdcb6e", edgecolor="white")
    plt.xlabel("Number of ChEMBL records aggregated per compound"); plt.ylabel("Compound count")
    plt.title("Replicate Depth per Compound")
    plt.tight_layout(); plt.savefig("eda_08_n_sources_distribution.png", dpi=150); plt.close()

print("[EDA] Saved EDA plots (eda_01 ... eda_08).\n")

# ---------------------------------------------------------------------------
# Final summary
# ---------------------------------------------------------------------------
print("=" * 78)
print("FINAL SUMMARY:")
print(f"  Descriptors_EGFR.csv         : {final.shape[0]} compounds x "
      f"{len(descriptor_names)} descriptors (full RDKit set)")
print(f"  Descriptors_EGFR_reduced.csv : {reduced.shape[0]} compounds x "
      f"{len(reduced_descriptor_names)} descriptors (|r| <= {CORR_THRESHOLD} pruned)")
print(f"  Unique scaffolds             : {df_eda['Scaffold'].nunique()}")
print(f"  pIC50 range: {final['pIC50'].min():.2f} to {final['pIC50'].max():.2f}")
print("=" * 78)
