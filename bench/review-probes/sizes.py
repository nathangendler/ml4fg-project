import json, sys
import numpy as np, scanpy as sc, scipy.sparse as sp
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(0)
ad = sc.read_10x_h5(sys.argv[1], gex_only=False); ad.var_names_make_unique()
ft = ad.var["feature_types"].values
rna = ad[:, ft == "Gene Expression"].copy(); atac = ad[:, ft == "Peaks"].copy()
rna.var["mt"] = rna.var_names.str.startswith("MT-")
sc.pp.calculate_qc_metrics(rna, qc_vars=["mt"], inplace=True, percent_top=None, log1p=False)
ac = np.asarray(atac.X.sum(1)).ravel()
keep = (rna.obs["n_genes_by_counts"] >= 200).values & (rna.obs["pct_counts_mt"] < 20).values & (ac >= 1000)
rna = rna[keep].copy(); atac = atac[keep].copy()
A = (atac.X > 0).astype(np.float32).tocsc()
of = np.asarray(A.mean(0)).ravel()
chrom = np.array([v.split(":")[0] for v in atac.var_names])
reg = np.where((of >= 0.01) & np.isin(chrom, ["chr8", "chr9"]))[0]
A = A[:, reg].tocsr()
w = rna.copy(); sc.pp.normalize_total(w, target_sum=1e4); sc.pp.log1p(w)
sc.pp.highly_variable_genes(w, n_top_genes=2000)
sc.pp.pca(w, n_comps=30, mask_var="highly_variable", random_state=0)
sc.pp.neighbors(w, random_state=0)
sc.tl.leiden(w, resolution=1.0, random_state=0, flavor="igraph", n_iterations=2, directed=False)
cl = w.obs["leiden"].astype(int).values
n = len(cl); split = np.zeros(n, int)
for c in np.unique(cl):
    idx = rng.permutation(np.where(cl == c)[0]); m = len(idx)
    split[idx[:int(0.1*m)]] = 2; split[idx[int(0.1*m):int(0.2*m)]] = 1
tr = split == 0; te = split == 2
mcs = []; mtype = []
for c in np.unique(cl):
    idx = np.where(te & (cl == c))[0]
    if len(idx) < 15: continue
    k = max(1, int(round(len(idx)/30)))
    lab = KMeans(k, n_init=3, random_state=0).fit(w.obsm["X_pca"][idx]).labels_ if k > 1 else np.zeros(len(idx), int)
    for j in range(k): mcs.append(idx[lab == j]); mtype.append(c)
mtype = np.array(mtype)

s=np.array([len(m) for m in mcs]); print("n_mc",len(s),"sizes pct0,5,25,50,75,95,100",np.percentile(s,[0,5,25,50,75,95,100]).tolist(),"lt10",int((s<10).sum()),"lt5",int((s<5).sum()))
