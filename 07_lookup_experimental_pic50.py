"""
07_lookup_experimental_pic50.py
Find experimental EGFR pIC50 for a compound that showed "no" under
In_Training_Set in Predictions_New_Compounds.csv.

There are three distinct reasons a real inhibitor can show up as "not in
training set", and this script checks all three, in order:

  (A) INCHIKEY MISMATCH -- your compound IS in Cleaned_EGFR.csv, but a
      different (chemically equivalent) SMILES string was used, so the
      exact-string match in 06 missed it. InChIKey is canonicalization-
      independent, so this recovers the true match.

  (B) FILTERED OUT BY SCRIPT 01 -- the compound has EGFR bioactivity data
      in your RAW EGFR_ChEMBL.csv export, but it was dropped during
      preprocessing (mutant-variant assay, wrong assay type, flagged
      duplicate, IC50 not exact-relation, etc). This tells you the
      experimental value plus WHY it isn't in your training set.

  (C) NOT IN YOUR LOCAL EXPORT AT ALL -- query the live ChEMBL REST API
      for bioactivity records against CHEMBL203 (EGFR) for this exact
      compound. Requires internet access to www.ebi.ac.uk.

Usage:
    python 07_lookup_experimental_pic50.py "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"
    python 07_lookup_experimental_pic50.py --name Gefitinib "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"
"""

import sys
import argparse
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import inchi
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")


def standardize(smi):
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None, None
        mol = rdMolStandardize.FragmentParent(mol)
        mol = rdMolStandardize.Uncharger().uncharge(mol)
        return Chem.MolToSmiles(mol), mol
    except Exception:
        return None, None


def to_inchikey(mol):
    try:
        return inchi.MolToInchiKey(mol)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# (A) InChIKey match against the cleaned training set
# ---------------------------------------------------------------------------
def check_cleaned_dataset(query_inchikey, path="Cleaned_EGFR.csv"):
    print(f"\n[A] Checking {path} by InChIKey (canonicalization-independent)...")
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        print(f"    {path} not found, skipping.")
        return None

    df["_inchikey"] = df["Smiles"].apply(
        lambda s: to_inchikey(Chem.MolFromSmiles(s)) if pd.notna(s) else None
    )
    hit = df[df["_inchikey"] == query_inchikey]
    if len(hit):
        row = hit.iloc[0]
        print(f"    MATCH: this compound IS in your training set "
              f"(pIC50 = {row['pIC50']:.3f}, n_sources = {row.get('n_sources', '?')}).")
        print("    The earlier 'no' was a SMILES-string canonicalization mismatch, "
              "not a true absence.")
        return row["pIC50"]
    print("    No match by InChIKey -- genuinely not in Cleaned_EGFR.csv.")
    return None


# ---------------------------------------------------------------------------
# (B) Check the RAW ChEMBL export -- was it filtered out, and why?
# ---------------------------------------------------------------------------
def check_raw_export(query_inchikey, path="EGFR_ChEMBL.csv"):
    print(f"\n[B] Checking raw {path} (pre-filtering) by InChIKey...")
    try:
        raw = pd.read_csv(path, sep=";", low_memory=False)
    except FileNotFoundError:
        print(f"    {path} not found, skipping.")
        return None

    raw["_inchikey"] = raw["Smiles"].apply(
        lambda s: to_inchikey(Chem.MolFromSmiles(s)) if pd.notna(s) else None
    )
    hits = raw[raw["_inchikey"] == query_inchikey].copy()
    if not len(hits):
        print("    No match in the raw export either -- not in your ChEMBL 203 download.")
        return None

    print(f"    Found {len(hits)} raw record(s) for this compound against EGFR assays "
          f"(pooled across ALL assay types/variants -- not yet comparable to your model).")

    # -----------------------------------------------------------------------
    # Apply the EXACT SAME filter chain as 01_data_preprocessing.py, so the
    # resulting value is apples-to-apples with what the model was trained on
    # (wild-type EGFR, biochemical assay, exact IC50 in nM, ChEMBL-clean).
    # -----------------------------------------------------------------------
    hits["Standard Relation"] = hits["Standard Relation"].astype(str).str.strip("'")
    f = hits.copy()
    n0 = len(f)
    f = f[f["Standard Type"] == "IC50"]
    f = f[f["Standard Relation"] == "="]
    f = f[f["Standard Units"] == "nM"]
    f = f[~f["Data Validity Comment"].isin(
        ["Outside typical range", "Potential transcription error"])]
    f = f[f["Potential Duplicate"] == 0]
    f = f[f["Assay Variant Mutation"].isna()]     # wild-type only, Step 5
    f = f[f["Assay Type"] == "B"]                 # biochemical only, Step 6
    f = f[pd.to_numeric(f["Standard Value"], errors="coerce") > 0]

    print(f"    After applying the SAME filters as 01_data_preprocessing.py "
          f"(IC50, '=', nM, ChEMBL-clean, non-duplicate, wild-type, biochemical): "
          f"{n0} -> {len(f)} record(s) survive.")

    cols = ["Standard Type", "Standard Relation", "Standard Value", "Standard Units",
            "pChEMBL Value", "Assay Type", "Assay Variant Mutation",
            "Data Validity Comment", "Potential Duplicate"]
    print(hits[cols].to_string(index=False))

    if len(f) == 0:
        print("    No records survive your pipeline's filters -- this compound has NO "
              "value that would be comparable to model predictions trained on "
              "Cleaned_EGFR.csv. (It may only have mutant-EGFR or non-biochemical data.)")
        return None

    vals = pd.to_numeric(f["Standard Value"])
    pic50 = -np.log10(vals * 1e-9)
    std = pic50.std() if len(pic50) > 1 else 0.0
    print(f"    Filtered, pipeline-consistent pIC50: median = {pic50.median():.3f} "
          f"across {len(pic50)} record(s), std = {std:.3f}")
    if std > 1.0:
        print("    NOTE: std > 1.0 -- under Step 8 of your own pipeline this compound "
              "would have been DROPPED for inconsistent replicates, same as any "
              "other compound with std > 1.0 log units.")
    return pic50.median()


# ---------------------------------------------------------------------------
# (C) Live ChEMBL REST API lookup (needs internet access)
# ---------------------------------------------------------------------------
def check_chembl_api(smiles, target_chembl_id="CHEMBL203"):
    print(f"\n[C] Querying the live ChEMBL API for activity against {target_chembl_id}...")
    try:
        import requests
    except ImportError:
        print("    'requests' not installed (pip install requests --break-system-packages). Skipping.")
        return None

    try:
        mol_resp = requests.get(
            "https://www.ebi.ac.uk/chembl/api/data/molecule.json",
            params={"molecule_structures__canonical_smiles__flexmatch": smiles},
            timeout=20,
        )
        mol_resp.raise_for_status()
        mols = mol_resp.json().get("molecules", [])
        if not mols:
            print("    No ChEMBL molecule record found for this structure "
                  "(flexmatch search) -- likely not in ChEMBL at all, or is too novel.")
            return None
        chembl_id = mols[0]["molecule_chembl_id"]
        print(f"    Found ChEMBL molecule: {chembl_id}")

        act_resp = requests.get(
            "https://www.ebi.ac.uk/chembl/api/data/activity.json",
            params={
                "molecule_chembl_id": chembl_id,
                "target_chembl_id": target_chembl_id,
                "standard_type": "IC50",
                "limit": 50,
            },
            timeout=20,
        )
        act_resp.raise_for_status()
        acts = act_resp.json().get("activities", [])
        if not acts:
            print(f"    No IC50 activity records against {target_chembl_id} for {chembl_id}.")
            return None

        vals = [float(a["standard_value"]) for a in acts
                if a.get("standard_value") and a.get("standard_units") == "nM"]
        if vals:
            pic50 = -np.log10(np.array(vals) * 1e-9)
            print(f"    {len(vals)} IC50 record(s) found. "
                  f"Median pIC50 = {np.median(pic50):.3f} "
                  f"(range {pic50.min():.3f}-{pic50.max():.3f})")
            return float(np.median(pic50))
        return None

    except requests.RequestException as e:
        print(f"    ChEMBL API request failed ({e}). Check network access to "
              f"www.ebi.ac.uk, or look the compound up manually at "
              f"https://www.ebi.ac.uk/chembl/")
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("smiles", nargs="*",
                         help="SMILES string. Quote it if it contains parentheses/spaces, "
                              "e.g. \"CC(=O)Oc1ccccc1C(=O)O\"")
    parser.add_argument("--name", default=None)
    args = parser.parse_args()

    if not args.smiles:
        parser.print_help()
        print(
            "\nNo SMILES was received -- your shell likely stripped the quotes "
            "(common in PowerShell/cmd, or with smart-quotes pasted from a doc).\n\n"
            "Try:\n"
            '  python 07_lookup_experimental_pic50.py --name Gefitinib '
            '"COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"\n\n'
            "If that still fails, run it interactively instead:\n"
            "  python 07_lookup_experimental_pic50.py --name Gefitinib\n"
            "  (it will then prompt you to paste the SMILES directly)"
        )
        smi = input("\nPaste SMILES here (or press Enter to quit): ").strip()
        if not smi:
            sys.exit(0)
        smiles_arg = smi
    else:
        # nargs="*" means an unquoted SMILES with spaces would arrive as multiple
        # tokens (e.g. shell split on parentheses in some configs) -- rejoin them.
        smiles_arg = " ".join(args.smiles)

    label = args.name or smiles_arg
    print(f"Looking up experimental EGFR pIC50 for: {label}")

    std_smiles, mol = standardize(smiles_arg)
    if mol is None:
        sys.exit(f"Could not parse the given SMILES: {smiles_arg!r}")
    key = to_inchikey(mol)
    print(f"Standardized SMILES: {std_smiles}")
    print(f"InChIKey: {key}")

    result = check_cleaned_dataset(key)
    if result is None:
        result = check_raw_export(key)
    if result is None:
        result = check_chembl_api(std_smiles)

    print("\n" + "=" * 60)
    if result is not None:
        print(f"RESULT: experimental pIC50 ~ {result:.3f} "
              f"(IC50 ~ {10 ** (9 - result):.1f} nM)")
    else:
        print("RESULT: no experimental EGFR IC50 value found in any source. "
              "This compound has no ground truth to compare against -- treat "
              "the model's prediction as untestable, not as validated.")
    print("=" * 60)


if __name__ == "__main__":
    main()
