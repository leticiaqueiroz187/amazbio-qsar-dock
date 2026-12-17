from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

def get_scaffold(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    core = MurckoScaffold.GetScaffoldForMol(mol)
    return Chem.MolToSmiles(core) if core is not None else ""

def morgan_fingerprint(smiles: str, radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(n_bits, dtype=np.int8)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    arr = np.zeros((n_bits,), dtype=np.int8)
    AllChem.DataStructs.ConvertToNumpyArray(fp, arr)
    return arr

def build_features(input_csv: str, output_csv: str, smiles_col: str = "canonical_smiles", test_size: float = 0.2) -> pd.DataFrame:
    df = pd.read_csv(input_csv)
    scaffolds = []
    fps = []
    tpsa_list = []
    hbd_list = []
    hba_list = []
    for smi in df[smiles_col]:
        scaffolds.append(get_scaffold(smi))
        fps.append(morgan_fingerprint(smi))
        mol = Chem.MolFromSmiles(smi)
        tpsa_list.append(round(Descriptors.TPSA(mol), 3) if mol else np.nan)
        hbd_list.append(Descriptors.NumHDonors(mol) if mol else np.nan)
        hba_list.append(Descriptors.NumHAcceptors(mol) if mol else np.nan)
    df["scaffold"] = scaffolds
    df["tpsa"] = tpsa_list
    df["hbd"] = hbd_list
    df["hba"] = hba_list
    # Divide por scaffold para que o mesmo esqueleto nao vaze entre treino e teste
    unique_scaffolds = df["scaffold"].drop_duplicates().tolist()
    n_test_scaffolds = max(1, int(round(len(unique_scaffolds) * test_size))) if len(unique_scaffolds) > 1 else 0
    test_scaffolds = set(unique_scaffolds[-n_test_scaffolds:]) if n_test_scaffolds > 0 else set()
    df["split"] = df["scaffold"].apply(lambda s: "test" if s in test_scaffolds else "train")
    fp_matrix = np.vstack(fps)
    fp_cols = [f"fp_{i}" for i in range(fp_matrix.shape[1])]
    fp_df = pd.DataFrame(fp_matrix, columns=fp_cols)
    out_df = pd.concat([df, fp_df], axis=1)
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    return out_df

if __name__ == "__main__":
    print("Gerando features e scaffold split...")
    feat_df = build_features("data/processed/curated_molecules.csv", "data/processed/features_molecules.csv")
    print(feat_df[["name", "scaffold", "tpsa", "hbd", "hba", "split"]])
    print(f"Total de colunas geradas: {feat_df.shape[1]}")
