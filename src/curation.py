from pathlib import Path
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, MolStandardize
from rdkit.Chem.inchi import MolToInchiKey

def canonicalize_smiles(smiles: str) -> str | None:
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None
    mol = MolStandardize.rdMolStandardize.LargestFragmentChooser().choose(mol)
    uncharger = MolStandardize.rdMolStandardize.Uncharger()
    mol = uncharger.uncharge(mol)
    Chem.SanitizeMol(mol)
    return Chem.MolToSmiles(mol, canonical=True)

def curate_molecules(input_csv: str, output_csv: str, smiles_col: str = "smiles") -> pd.DataFrame:
    df = pd.read_csv(input_csv)
    rows = []
    for _, row in df.iterrows():
        can_smi = canonicalize_smiles(row.get(smiles_col))
        if not can_smi:
            continue
        mol = Chem.MolFromSmiles(can_smi)
        clean_row = dict(row)
        clean_row["canonical_smiles"] = can_smi
        clean_row["inchikey"] = MolToInchiKey(mol)
        clean_row["mol_wt"] = round(Descriptors.MolWt(mol), 3)
        clean_row["logp"] = round(Descriptors.MolLogP(mol), 3)
        rows.append(clean_row)
    curated = pd.DataFrame(rows)
    if not curated.empty:
        curated = curated.drop_duplicates(subset=["inchikey"]).reset_index(drop=True)
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    curated.to_csv(out_path, index=False)
    return curated

if __name__ == "__main__":
    print("Iniciando curadoria...")
    sample_in = Path("data/raw/sample_molecules.csv")
    sample_in.parent.mkdir(parents=True, exist_ok=True)
    if not sample_in.exists():
        pd.DataFrame({"name": ["cafeina", "aspirina", "invalido"], "smiles": ["CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "CC(=O)OC1=CC=CC=C1C(=O)O", "C1CC??"]}).to_csv(sample_in, index=False)
    result = curate_molecules(str(sample_in), "data/processed/curated_molecules.csv")
    print(f"Moléculas válidas e únicas: {len(result)}")
    print(result[["name", "canonical_smiles", "mol_wt", "logp"]])
