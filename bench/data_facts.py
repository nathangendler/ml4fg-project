import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from sklearn.cluster import KMeans

dl = Path(sys.argv[1])
out = Path(sys.argv[2])

ad = sc.read_10x_h5(dl / "pbmc.h5", gex_only=False)
ad.var_names_make_unique()
ft = ad.var["feature_types"].values
rna = ad[:, ft == "Gene Expression"].copy()
atac = ad[:, ft == "Peaks"].copy()
facts = {"cells_raw": int(ad.n_obs), "peaks_raw": int(atac.n_vars), "genes_raw": int(rna.n_vars)}

rna.var["mt"] = rna.var_names.str.startswith("MT-")
sc.pp.calculate_qc_metrics(rna, qc_vars=["mt"], inplace=True, percent_top=None, log1p=False)
atac_counts = np.asarray(atac.X.sum(1)).ravel()
keep = (rna.obs["n_genes_by_counts"] >= 200).values & (rna.obs["pct_counts_mt"] < 20).values & (atac_counts >= 1000)
rna = rna[keep].copy()
atac = atac[keep].copy()
facts["qc_rule"] = "RNA genes>=200, mito<20%, ATAC peak counts>=1000"
facts["cells_qc"] = int(rna.n_obs)

open_frac = np.asarray((atac.X > 0).mean(0)).ravel()
facts["peaks_1pct"] = int((open_frac >= 0.01).sum())

lam = pd.read_csv(dl / "lambert_db.csv")
lam_tfs = set(lam.loc[lam["Is TF?"] == "Yes", "HGNC symbol"].astype(str))
facts["lambert_tfs"] = len(lam_tfs)
jas = json.load(open(dl / "jaspar_human_p1.json"))
assert jas["next"] is None
jas_names = set()
for r in jas["results"]:
    for part in r["name"].upper().split("::"):
        jas_names.add(part)
facts["jaspar_human_core_matrices"] = jas["count"]
facts["jaspar_human_names"] = len(jas_names)
tf_motif = lam_tfs & jas_names
facts["lambert_with_jaspar"] = len(tf_motif)

expr_frac = np.asarray((rna.X > 0).mean(0)).ravel()
detected = expr_frac >= 0.01
in_tf = rna.var_names.isin(sorted(tf_motif))
in_lam = rna.var_names.isin(sorted(lam_tfs))
facts["tfs_final"] = int((in_tf & detected).sum())
facts["tfs_lambert_detected_no_motif_filter"] = int((in_lam & detected).sum())

X_tf = rna.X[:, in_tf & detected].tocsr()
per_cell = np.diff(X_tf.indptr)


def summ(v):
    return {"median": float(np.median(v)), "p90": float(np.percentile(v, 90)), "max": int(v.max()), "mean": float(v.mean())}


facts["tf_keys_per_cell"] = summ(per_cell)

work = rna.copy()
sc.pp.normalize_total(work, target_sum=1e4)
sc.pp.log1p(work)
sc.pp.highly_variable_genes(work, n_top_genes=2000)
sc.pp.pca(work, n_comps=30, mask_var="highly_variable", random_state=0)
sc.pp.neighbors(work, random_state=0)
sc.tl.leiden(work, resolution=1.0, random_state=0, flavor="igraph", n_iterations=2, directed=False)
labels = np.full(work.n_obs, -1)
nxt = 0
for cl in work.obs["leiden"].unique():
    idx = np.where(work.obs["leiden"].values == cl)[0]
    k = max(1, int(round(len(idx) / 30)))
    km = KMeans(n_clusters=k, n_init=3, random_state=0).fit(work.obsm["X_pca"][idx]) if k > 1 else None
    lab = km.labels_ if km is not None else np.zeros(len(idx), int)
    labels[idx] = lab + nxt
    nxt += k
M = sp.csr_matrix((np.ones(len(labels)), (labels, np.arange(len(labels)))), shape=(nxt, len(labels)))
mc_tf = (M @ X_tf).tocsr()
mc_tf.eliminate_zeros()
sizes = np.asarray(M.sum(1)).ravel()
facts["leiden_clusters"] = int(work.obs["leiden"].nunique())
facts["metacells"] = int(nxt)
facts["metacell_size"] = summ(sizes)
facts["tf_keys_per_metacell"] = summ(np.diff(mc_tf.indptr))
json.dump(facts, open(out, "w"), indent=1)
print(json.dumps(facts, indent=1))
