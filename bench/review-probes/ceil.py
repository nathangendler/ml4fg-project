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
F = np.vstack([np.asarray(A[m].mean(0)).ravel() for m in mcs])
H1 = []; H2 = []
for m in mcs:
    p = rng.permutation(m); h = len(p)//2
    H1.append(np.asarray(A[p[:h]].mean(0)).ravel()); H2.append(np.asarray(A[p[h:]].mean(0)).ravel())
H1 = np.vstack(H1); H2 = np.vstack(H2)
T = np.vstack([np.asarray(A[tr & (cl == c)].mean(0)).ravel() for c in mtype])
def rowcorr(P, O):
    P = P - P.mean(0); O = O - O.mean(0)
    d = np.sqrt((P**2).sum(0)*(O**2).sum(0)); r = np.full(P.shape[1], np.nan); ok = d > 0
    r[ok] = (P*O).sum(0)[ok]/d[ok]; return r
r_type = rowcorr(T, F); r_half = rowcorr(H1, H2)
sb = 2*r_half/(1+r_half)
def summ(x): return [float(np.nanmean(x)), float(np.nanmedian(x))]
out = {"metacells": len(mcs), "regions": int(len(reg)), "sizes_med": float(np.median([len(m) for m in mcs]))}
out["r_half_mean_med"] = summ(r_half); out["SB_mean_med"] = summ(sb)
out["frac_r_half_le0"] = float(np.nanmean(r_half <= 0))
sq = np.sqrt(np.clip(sb, 0, None)); out["sqrtSB_clip_mean_med"] = summ(sq)
out["sqrt_of_mean_SB"] = float(np.sqrt(np.nanmean(sb)))
# repeated half splits, 20x
R = []
for s in range(20):
    g = np.random.default_rng(100+s); a=[]; b=[]
    for m in mcs:
        p = g.permutation(m); h = len(p)//2
        a.append(np.asarray(A[p[:h]].mean(0)).ravel()); b.append(np.asarray(A[p[h:]].mean(0)).ravel())
    R.append(rowcorr(np.vstack(a), np.vstack(b)))
R = np.nanmean(np.vstack(R), 0); sbR = 2*R/(1+R)
out["rep20_SB_mean_med"] = summ(sbR); out["rep20_sqrtSB_clip_mean_med"] = summ(np.sqrt(np.clip(sbR,0,None)))
out["oracle_typemean_mean_med"] = summ(r_type)
# simulation check: true p, binomial 30 cells, predictor = p
g = np.random.default_rng(1); P = g.beta(0.3, 3, size=(len(mcs), 4000)); n=30
O = g.binomial(n, P)/n; Oa = g.binomial(n//2, P)/(n//2); Ob = g.binomial(n//2, P)/(n//2)
rh = rowcorr(Oa, Ob); sbs = 2*rh/(1+rh)
out["sim_corr_truth_obs_mean"] = float(np.nanmean(rowcorr(P, O)))
out["sim_SB_mean"] = float(np.nanmean(sbs)); out["sim_sqrtSB_mean"] = float(np.nanmean(np.sqrt(np.clip(sbs,0,None))))
print(json.dumps(out, indent=1))
