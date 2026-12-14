"""Deterministic PBMC cell split (autonomy addendum section 3): sorted RNA obs_names, default_rng(0).permutation,
train = floor(0.81 N), validation = floor(0.09 N), test = rest."""
import sys, pathlib
import anndata as ad, numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import common

def main():
    I = common.inputs()["pbmc"]
    rna = ad.read_h5ad(I["rna"], backed="r")
    atac = ad.read_h5ad(I["atac"], backed="r")
    names = pd.Index(rna.obs_names).str.replace(r"[_-](RNA|ATAC)$", "", regex=True)
    assert set(names) == set(pd.Index(atac.obs_names).str.replace(r"[_-](RNA|ATAC)$", "", regex=True))
    ids = np.array(sorted(names))
    perm = np.random.default_rng(0).permutation(len(ids))
    n = len(ids); ntr = int(np.floor(0.81 * n)); nva = int(np.floor(0.09 * n))
    part = np.empty(n, dtype=object)
    part[perm[:ntr]] = "train"; part[perm[ntr:ntr + nva]] = "val"; part[perm[ntr + nva:]] = "test"
    df = pd.DataFrame({"cell_id": ids, "partition": part})
    out = common.HERE / "split_pbmc.csv"
    df.to_csv(out, index=False)
    print(df["partition"].value_counts().to_dict(), common.sha256_file(out))

if __name__ == "__main__":
    main()
