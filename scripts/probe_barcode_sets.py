"""Stores the barcode sets that the genomics review probes named by Leiden cluster id.

The probes (bench/review-probes/genlens/tfcheck.py, rounds 1 to 4 in docs/reviews/) cluster QC cells
exactly as bench/data_facts.py does. Ids are only stable under that clustering, so the sizes and marker
detections the reviews reported are asserted before the sets are written.
"""
from ml4fg.paths import RAW, ROOT
from ml4fg.pbmc import detection_by_cluster, leiden_clusters, load_pbmc, qc_mask

SETS = {
    "mixed_b_mono": ["10"],
    "mixed_b_t": ["12"],
    "mixed_mono_t": ["9"],
    "cytotoxic_t": ["3", "11", "16"],
}
REPORTED = {
    "10": {"n": 84, "MS4A1": 0.94, "CD14": 0.51},
    "12": {"n": 116, "MS4A1": 0.96, "CD3E": 0.54},
    "9": {"n": 436, "CD3E": 0.56},
    "3": {"n": 131, "CD3E": 0.61, "NKG7": 0.47},
}
OUT = ROOT / "tests" / "data" / "pbmc_barcodes"

rna, atac = load_pbmc(RAW / "pbmc.h5")
keep = qc_mask(rna, atac)
rna = rna[keep].copy()
cl = leiden_clusters(rna)
det = detection_by_cluster(rna, cl, ["MS4A1", "CD14", "CD3E", "NKG7", "GNLY"])
counts = {c: int((cl == c).sum()) for c in sorted(set(cl), key=int)}
for c, rep in REPORTED.items():
    assert counts[c] == rep["n"], (c, counts[c], rep)
    for g, v in rep.items():
        if g != "n":
            assert round(det.loc[c, g], 2) == v, (c, g, det.loc[c, g], v)
assert counts["11"] + counts["16"] == 917
OUT.mkdir(parents=True, exist_ok=True)
for name, ids in SETS.items():
    bcs = sorted(rna.obs_names[[c in ids for c in cl]])
    (OUT / f"{name}.txt").write_text("\n".join(bcs) + "\n")
    print(name, ids, len(bcs))
