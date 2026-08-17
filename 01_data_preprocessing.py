"""
01_data_preprocessing.py
EGFR (CHEMBL203) bioactivity data preprocessing pipeline
Raw ChEMBL export -> Cleaned_EGFR.csv (Smiles, pIC50)
"""

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

# ---------------------------------------------------------------------------
# Step 0 — Load and select relevant columns
# ---------------------------------------------------------------------------
df = pd.read_csv("EGFR_ChEMBL.csv", sep=';', low_memory=False)

cols = ['Molecule ChEMBL ID', 'Smiles', 'Standard Type', 'Standard Relation',
        'Standard Value', 'Standard Units', 'pChEMBL Value',
        'Data Validity Comment', 'Potential Duplicate', 'Assay Type',
        'Assay Variant Mutation', 'Target ChEMBL ID']
df = df[cols]

print(f"[Step 0] Loaded raw ChEMBL export and selected {len(cols)} relevant columns "
      f"-> {df.shape[0]} rows, {df.shape[1]} columns")

# ---------------------------------------------------------------------------
# Step 1 — Filter to confirmed IC50, nM, exact ('=') values
# (Fix: robust relation matching instead of relying on the literal "'='"
#  string quirk of this particular ChEMBL export)
# ---------------------------------------------------------------------------
df['Standard Relation'] = df['Standard Relation'].astype(str).str.strip("'")

before = df.shape[0]
df = df[df['Standard Type'] == 'IC50']
df = df[df['Standard Relation'] == '=']
df = df[df['Standard Units'] == 'nM']

print(f"[Step 1] Filtered to Standard Type == 'IC50', Relation == '=', Units == 'nM' "
      f"-> {before} to {df.shape[0]} rows ({before - df.shape[0]} removed)")

# ---------------------------------------------------------------------------
# Step 2 — Drop missing SMILES / missing activity values
# ---------------------------------------------------------------------------
before = df.shape[0]
df = df.dropna(subset=['Smiles', 'Standard Value'])

print(f"[Step 2] Dropped rows with missing Smiles or Standard Value "
      f"-> {before} to {df.shape[0]} rows ({before - df.shape[0]} removed)")

# ---------------------------------------------------------------------------
# Step 3 — Drop ChEMBL-flagged bad data
# ---------------------------------------------------------------------------
before = df.shape[0]
df = df[~df['Data Validity Comment'].isin(
    ['Outside typical range', 'Potential transcription error'])]

print(f"[Step 3] Removed rows flagged 'Outside typical range' or "
      f"'Potential transcription error' -> {before} to {df.shape[0]} rows "
      f"({before - df.shape[0]} removed)")

# ---------------------------------------------------------------------------
# Step 4 — Remove ChEMBL-flagged potential duplicates
# ---------------------------------------------------------------------------
before = df.shape[0]
df = df[df['Potential Duplicate'] == 0]

print(f"[Step 4] Removed rows flagged as Potential Duplicate "
      f"-> {before} to {df.shape[0]} rows ({before - df.shape[0]} removed)")

# ---------------------------------------------------------------------------
# Step 5 — Decide assay scope: keep wild-type EGFR only (drop mutant assays)
# ---------------------------------------------------------------------------
before = df.shape[0]
df = df[df['Assay Variant Mutation'].isna()]

print(f"[Step 5] Restricted to wild-type EGFR assays (dropped T790M/L858R/"
      f"C797S/etc. mutant assays) -> {before} to {df.shape[0]} rows "
      f"({before - df.shape[0]} removed)")

# ---------------------------------------------------------------------------
# Step 6 — Restrict to one assay type (biochemical, 'B')
# ---------------------------------------------------------------------------
before = df.shape[0]
df = df[df['Assay Type'] == 'B']

print(f"[Step 6] Restricted to biochemical assays (Assay Type == 'B') "
      f"-> {before} to {df.shape[0]} rows ({before - df.shape[0]} removed)")

# ---------------------------------------------------------------------------
# Step 7 — Convert IC50 -> pIC50, cross-check against ChEMBL's pChEMBL Value
# (Fix: guard against non-positive Standard Value before log transform)
# ---------------------------------------------------------------------------
before = df.shape[0]
df = df[df['Standard Value'] > 0]
print(f"[Step 7a] Guarded against non-positive Standard Value before log "
      f"transform -> {before} to {df.shape[0]} rows ({before - df.shape[0]} removed)")

df['pIC50_calc'] = -np.log10(df['Standard Value'] * 1e-9)

check = df.dropna(subset=['pChEMBL Value'])
diff = (check['pIC50_calc'] - check['pChEMBL Value']).abs()
print(f"[Step 7b] Converted IC50 (nM) to pIC50 and cross-checked against "
      f"ChEMBL's own pChEMBL Value on {len(check)} rows "
      f"(mean abs diff = {diff.mean():.5f}, max abs diff = {diff.max():.5f})")

# ---------------------------------------------------------------------------
# Step 8 — Aggregate replicate measurements per compound
# ---------------------------------------------------------------------------
agg = (df.groupby('Molecule ChEMBL ID')
         .agg(Smiles=('Smiles', 'first'),
              pIC50=('pIC50_calc', 'median'),
              pIC50_std=('pIC50_calc', 'std'),
              n_records=('pIC50_calc', 'count'))
         .reset_index())

before = agg.shape[0]
agg = agg[(agg['pIC50_std'].isna()) | (agg['pIC50_std'] <= 1.0)]

print(f"[Step 8] Aggregated replicate measurements per compound (median pIC50) "
      f"and dropped compounds with inconsistent replicates (std > 1.0 log unit) "
      f"-> {before} to {agg.shape[0]} unique compounds "
      f"({before - agg.shape[0]} removed)")

# ---------------------------------------------------------------------------
# Step 9 — Structure standardization with RDKit
# (Fix: wrap standardization in try/except so a single malformed
#  structure can't crash the whole pipeline)
# ---------------------------------------------------------------------------
def standardize(smi):
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        mol = rdMolStandardize.FragmentParent(mol)   # strip salts, keep largest fragment
        mol = rdMolStandardize.Uncharger().uncharge(mol)  # neutralize charges
        return Chem.MolToSmiles(mol)                  # canonical SMILES
    except Exception:
        return None

before = agg.shape[0]
agg['Smiles_clean'] = agg['Smiles'].apply(standardize)
n_failed = agg['Smiles_clean'].isna().sum()
agg = agg.dropna(subset=['Smiles_clean'])

print(f"[Step 9] Standardized structures with RDKit (salt stripping, charge "
      f"neutralization, canonical SMILES) -> {n_failed} structures failed to "
      f"parse/standardize and were dropped ({before} to {agg.shape[0]} rows)")

# ---------------------------------------------------------------------------
# Step 10 — Deduplicate at the structure level (not just ChEMBL ID)
# ---------------------------------------------------------------------------
before = agg.shape[0]
final = (agg.groupby('Smiles_clean')
            .agg(pIC50=('pIC50', 'median'),
                 n_sources=('Molecule ChEMBL ID', 'count'))
            .reset_index()
            .rename(columns={'Smiles_clean': 'Smiles'}))

print(f"[Step 10] Deduplicated at the canonical-structure level (merges "
      f"different ChEMBL IDs mapping to the same structure, e.g. salt forms) "
      f"-> {before} to {final.shape[0]} unique structures")

# ---------------------------------------------------------------------------
# Step 11 — Save the cleaned dataset
# ---------------------------------------------------------------------------
final.to_csv("Cleaned_EGFR.csv", index=False)

print(f"\n[Step 11] Saved cleaned dataset to Cleaned_EGFR.csv")
print(f"[Final Summary] Cleaned_EGFR.csv contains {final.shape[0]} unique EGFR "
      f"(wild-type, biochemical IC50) compounds with columns "
      f"{list(final.columns)}. pIC50 range: {final['pIC50'].min():.2f} to "
      f"{final['pIC50'].max():.2f}, mean = {final['pIC50'].mean():.2f}, "
      f"median = {final['pIC50'].median():.2f}.")
