import json

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from ml4fg.paths import PROCESSED, RAW, RESULTS
from ml4fg.pbmc import (
    AUTOSOMES,
    MIXED_RULE_MARKERS,
    detection_by_cluster,
    leiden_clusters,
    load_pbmc,
    mixed_clusters,
    parse_peaks,
    qc_mask,
    scrublet_calls,
)

SCRUBLET_RATE = 0.08
SCRUBLET_THRESHOLD = 0.25
SCRUBLET_SEED = 0

rna, atac = load_pbmc(RAW / "pbmc.h5")
facts = {"cells_raw": int(rna.n_obs), "genes_raw": int(rna.n_vars), "peaks_raw": int(atac.n_vars)}

bed = pd.read_csv(RAW / "pbmc_atac_peaks.bed", sep="\t", comment="#", header=None, usecols=[0, 1, 2])
peaks = parse_peaks(atac.var_names)
facts["peaks_match_bed"] = bool(
    len(bed) == len(peaks) and (bed[0].values == peaks.chrom.values).all()
    and (bed[1].values == peaks.start.values).all() and (bed[2].values == peaks.end.values).all()
)
assert facts["peaks_match_bed"]

keep = qc_mask(rna, atac)
facts["cells_qc"] = int(keep.sum())
rna, atac = rna[keep].copy(), atac[keep].copy()

leiden = leiden_clusters(rna)
facts["leiden_clusters_qc"] = int(len(set(leiden)))
markers = [g for genes in MIXED_RULE_MARKERS.values() for g in genes]
det = detection_by_cluster(rna, leiden, markers)
det["n"] = pd.Series(leiden).value_counts()
mixed = mixed_clusters(det)
in_mixed = np.isin(leiden, mixed)

scores, doublet, auto_threshold = scrublet_calls(rna.X.tocsc(), SCRUBLET_RATE, SCRUBLET_THRESHOLD, SCRUBLET_SEED)
facts["scrublet"] = {
    "expected_doublet_rate": SCRUBLET_RATE,
    "threshold": SCRUBLET_THRESHOLD,
    "random_state": SCRUBLET_SEED,
    "automatic_threshold_not_used": round(auto_threshold, 4),
    "removed": int(doublet.sum()),
}
facts["cluster_rule"] = {
    "clusters_removed": {c: int(det.loc[c, "n"]) for c in mixed},
    "removed": int(in_mixed.sum()),
    "removed_only_by_cluster_rule": int((in_mixed & ~doublet).sum()),
}
facts["removed_by_both"] = int((in_mixed & doublet).sum())
retained = ~doublet & ~in_mixed
facts["cells_retained"] = int(retained.sum())

cells = pd.DataFrame(
    {"leiden_qc": leiden, "doublet_score": scores, "scrublet_doublet": doublet, "mixed_cluster": in_mixed, "retained": retained},
    index=rna.obs_names,
)
PROCESSED.mkdir(parents=True, exist_ok=True)
cells.to_csv(PROCESSED / "qc_cells.tsv.gz", sep="\t", index_label="barcode")

rna, atac = rna[retained].copy(), atac[retained].copy()
binary = atac.X.tocsr().astype(bool).astype(np.uint8)
open_frac = np.asarray(binary.mean(0)).ravel()
auto = peaks.chrom.isin(AUTOSOMES).values
keep_peak = auto & (open_frac >= 0.01)
facts["peaks_autosomal"] = int(auto.sum())
facts["peaks_kept"] = int(keep_peak.sum())
facts["peaks_1pct_all_chrom_retained_cells"] = int((open_frac >= 0.01).sum())

rna.obs = pd.DataFrame(index=rna.obs_names)
rna.var = rna.var[["gene_ids"]].copy()
rna.write_h5ad(PROCESSED / "rna_retained.h5ad", compression="gzip")
var = peaks[keep_peak].set_index("peak")
var["open_frac"] = open_frac[keep_peak]
atac_out = ad.AnnData(X=sp.csr_matrix(binary[:, keep_peak]), obs=pd.DataFrame(index=rna.obs_names), var=var)
atac_out.write_h5ad(PROCESSED / "atac.h5ad", compression="gzip")

det.round(3).to_csv(RESULTS / "qc_cluster_markers.tsv", sep="\t", index_label="leiden_qc")
(RESULTS / "qc.json").write_text(json.dumps(facts, indent=1) + "\n")
print(json.dumps(facts, indent=1))
