import gzip
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
from rdkit.SimDivFilters import rdSimDivPickers

ROOT = Path(__file__).resolve().parent
GROUPS = range(1, 11)
MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def diversity(smiles):
    mols = [Chem.MolFromSmiles(s) for s in sorted(smiles)]
    fps = [MORGAN.GetFingerprint(m) for m in mols]
    picks, _ = rdSimDivPickers.MaxMinPicker().LazyBitVectorPickWithThreshold(fps, 100, 100, 0.75, seed=0)
    keys = [MACCSkeys.GenMACCSKeys(m) for m in mols]
    nearest = [1 - max(DataStructs.BulkTanimotoSimilarity(fp, keys[:i] + keys[i+1:]))
               for i, fp in enumerate(keys)]
    return len(picks), np.sum(nearest)


def read_group(g):
    rows = []
    with gzip.open(ROOT / "SDF" / f"G{g:02d}.sdf.gz", "rb") as f:
        for mol in Chem.ForwardSDMolSupplier(f, sanitize=False, removeHs=False):
            tag = mol.GetProp
            pocket = tag("pocket_id")
            target = "_".join(pocket.split("_")[:2])
            rows.append((int(tag("selection_group")), int(tag("pocket_number")), target, pocket,
                         tag("_Name"), tag("source_SMILES"), float(tag("minimizedAffinity")), float(tag("CNNaffinity"))))
    df = pd.DataFrame(rows, columns=["group", "pocket", "target_id", "pocket_id", "pose_id", "SMILES", "vina", "cnn"])
    pockets = df.groupby("pocket")
    if not df.group.eq(g).all() or len(pockets) != 100 or not pockets.size().eq(100).all():
        raise ValueError(f"G{g:02d} 的分组或口袋分子数不符")
    scores = [(p, *diversity(part.SMILES)) for p, part in pockets]
    return df.merge(pd.DataFrame(scores, columns=["pocket", "circle", "bottleneck"]), on="pocket")


def plot(df):
    fig = plt.figure(figsize=(18, 10), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 2])
    pockets = df.drop_duplicates(["group", "pocket"])
    for ax, key in zip(top.subplots(1, 2), ["circle", "bottleneck"]):
        ax.boxplot(pockets.pivot(index="pocket", columns="group", values=key), showmeans=True)
        ax.set(title=key.title(), xlabel="Group")

    for ax, (g, data) in zip(bottom.subplots(2, 5, sharex=True, sharey=True).flat, df.groupby("group")):
        x, y = data.vina, data.cnn
        ax.scatter(x, y, s=2, alpha=.2)
        ax.set(title=f"G{g:02d}", xlabel=f"Vina {x.mean():.3f} ({x.var(ddof=0):.3f})",
               ylabel=f"CNNaffinity {y.mean():.3f} ({y.var(ddof=0):.3f})")
    fig.savefig(ROOT / "distribution1.png", dpi=180)


if __name__ == "__main__":
    with ProcessPoolExecutor(10) as pool:
        df = pd.concat(pool.map(read_group, GROUPS), ignore_index=True)
    df.to_csv(ROOT / "molecules.csv", index=False)
    plot(df)
