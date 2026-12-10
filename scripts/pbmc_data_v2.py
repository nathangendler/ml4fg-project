"""Data v2: per fold, peaks and TFs kept by the 1% rules on that fold's training cells only, and metacells of
about 30 and about 10 cells, grouped on v1's stored per-fold PCA. Writes paths.fold_root("v2", size, k) and
results/phase1_v2."""
import json
import shutil

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pyfaidx

from ml4fg import folds as F
from ml4fg.paths import PROCESSED, RAW, RESULTS, ROOT, fold_root
from ml4fg.pbmc import load_pbmc, lognorm, parse_peaks
from ml4fg.seqs import SEQ_LEN, one_hot, windows
from ml4fg.tfs import jaspar_motifs, lambert_tfs, load_tf_list

SIZES = [30, 10]
OUT = ROOT / "results" / "phase1_v2"
OUT.mkdir(parents=True, exist_ok=True)

rna = ad.read_h5ad(PROCESSED / "rna.h5ad")
lg = lognorm(rna)

_, atac = load_pbmc(RAW / "pbmc.h5")
atac = atac[rna.obs_names]
binary = atac.X.tocsr().astype(bool).astype(np.uint8)
peaks = parse_peaks(atac.var_names)
del atac

v1 = ad.read_h5ad(PROCESSED / "atac.h5ad")
v1_cols = peaks["peak"].reset_index().set_index("peak").loc[v1.var_names, "index"].values
assert (rna.obs_names == v1.obs_names).all()
assert (binary[:, v1_cols] != v1.X).nnz == 0, "raw peak matrix of retained cells does not reproduce atac.h5ad"
v1_peaks = set(v1.var_names)
del v1

lam = lambert_tfs(RAW / "lambert_db.csv")
motifs = jaspar_motifs(RAW / "jaspar_human_p1.json")
v1_tfs = set(load_tf_list(RESULTS / "tf_list_pbmc.tsv"))

keep, tf_lists = {}, {}
for k in F.FOLDS:
    train = F.fold_split(rna.obs, F.FOLDS[k])[0] == "train"
    keep[k] = F.training_peaks(binary, peaks["chrom"].values, train)
    table = F.training_tfs(rna, train, lam, motifs)
    table.round({"detection": 5}).to_csv(OUT / f"tf_list_fold{k}.tsv", sep="\t", index=False)
    tf_lists[k] = table["gene"].tolist()

union = np.logical_or.reduce(list(keep.values()))
fasta = pyfaidx.Fasta(str(RAW / "hg38.fa"), as_raw=True, sequence_always_upper=False)
win = windows(peaks[union], {c: len(fasta[c]) for c in peaks.loc[union, "chrom"].unique()})
win["atac_index"] = np.where(union)[0]
win = win[win.inside].reset_index(drop=True)
onehot = np.zeros((len(win), SEQ_LEN, 4), np.uint8)
for i, r in enumerate(win.itertuples()):
    onehot[i] = one_hot(fasta[r.chrom][r.wstart:r.wend])

binary = binary.tocsc()
summary = {
    "atac_index": "column in the raw 10x peak matrix (data/raw/pbmc.h5), not in atac.h5ad",
    "pca": "v1's stored per-fold PCA, reused: a refit on the same HVGs and training cells differs by "
           "pca_refit_max_abs_component_diff and moves borderline cells between k-means clusters",
    "folds": {},
}
for k, lineage in F.FOLDS.items():
    rows = np.where(keep[k][win["atac_index"].values])[0]
    regions = win.loc[rows, ["peak", "chrom", "wstart", "wend", "atac_index"]].reset_index(drop=True)
    regions["chrom"] = regions["chrom"].astype(str)
    regions["split"] = F.region_split(regions["chrom"])
    atac_bin = binary[:, regions["atac_index"].values].tocsr().astype(np.float32)
    v1_cells = pd.read_csv(F.fold_dir(k) / "cells.tsv.gz", sep="\t", index_col="barcode")
    v1_pca = ad.read_h5ad(F.fold_dir(k) / "metacells.h5ad", backed="r").uns["pca"]
    pca = {"hvg": [str(g) for g in v1_pca["hvg"]], "mean": np.asarray(v1_pca["mean"]), "components": np.asarray(v1_pca["components"])}
    pca["explained_variance_ratio_sum"] = json.loads((F.fold_dir(k) / "fold.json").read_text())["pca_explained_variance_ratio_sum"]
    refit = F.fit_pca(lg, v1_cells["split"].values == "train")
    assert refit["hvg"] == pca["hvg"], f"fold {k}: HVGs differ from v1"
    refit_diff = float(np.abs(np.abs(refit["components"]) - np.abs(pca["components"])).max())
    fold_peaks = set(peaks.loc[keep[k], "peak"])

    for size in SIZES:
        cells, mc, info = F.build_fold(k, rna, lg, atac_bin, regions, tf_lists[k], size=size, pca=pca)
        assert (cells.index == v1_cells.index).all() and (cells["split"] == v1_cells["split"]).all(), f"fold {k}: cell split differs from v1"
        if size == 30:
            assert (cells["metacell"] == v1_cells["metacell"].fillna("")).all(), f"fold {k}: size-30 metacells differ from v1"
        d = fold_root("v2", size, k)
        F.write_fold(d, cells, mc, info)
        regions.to_csv(d / "regions.tsv.gz", sep="\t", index=False)
        if size == SIZES[0]:
            with h5py.File(d / "sequences.h5", "w") as f:
                f.create_dataset("onehot", data=onehot[rows], chunks=(256, SEQ_LEN, 4), compression="lzf")
                for col in ["peak", "chrom"]:
                    f.create_dataset(col, data=regions[col].astype(str).values.astype("S"))
                for col in ["wstart", "wend", "atac_index"]:
                    f.create_dataset(col, data=regions[col].values.astype(np.int64))
                f.attrs["bases"] = "ACGT"
                f.attrs["seq_len"] = SEQ_LEN
            first = d
        else:
            shutil.copyfile(first / "sequences.h5", d / "sequences.h5")

        train_n = mc.obs.loc[mc.obs["split"] == "train", "n_cells"].values
        summary["folds"][f"size{size}/fold{k}"] = {
            "heldout_lineage": lineage,
            "regions": {s: int((regions["split"] == s).sum()) for s in F.SPLITS},
            "peaks_passing_filter": len(fold_peaks),
            "regions_dropped_chrom_end": len(fold_peaks) - len(regions),
            "peaks_gained_vs_v1": len(fold_peaks - v1_peaks),
            "peaks_lost_vs_v1": len(v1_peaks - fold_peaks),
            "tfs": len(tf_lists[k]),
            "tfs_gained_vs_v1": sorted(set(tf_lists[k]) - v1_tfs),
            "tfs_lost_vs_v1": sorted(v1_tfs - set(tf_lists[k])),
            "train_metacells": int(len(train_n)),
            "train_metacell_size": {"min": int(train_n.min()), "median": float(np.median(train_n)), "max": int(train_n.max())},
            "metacells": info["metacells"],
            "untrained_tfs": info["untrained_tfs"],
            "pca_refit_max_abs_component_diff": refit_diff,
        }
        print(f"size{size}/fold{k}", json.dumps(summary["folds"][f"size{size}/fold{k}"]))

(OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
