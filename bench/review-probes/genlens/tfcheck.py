import sys, numpy as np, pandas as pd, scanpy as sc
ad = sc.read_10x_h5(sys.argv[1], gex_only=False); ad.var_names_make_unique()
ft=ad.var["feature_types"].values
rna=ad[:,ft=="Gene Expression"].copy(); atac=ad[:,ft=="Peaks"]
pk=atac.var_names.to_series()
co=pk.str.extract(r"^([^:]+):(\d+)-(\d+)$"); print("unparsed",co[0].isna().sum(), pk[co[0].isna()].head(3).tolist(), pk.head(2).tolist()); co=co.dropna(); w=co[2].astype(int)-co[1].astype(int)
print("peak width quantiles", w.quantile([.1,.5,.9,.99]).to_dict(), "frac>1344", (w>1344).mean(), "chroms nonauto", (~co[0].str.match(r'chr\d+$')).sum())
print("atac max value", atac.X.max(), "frac==1 of nonzero", (atac.X.data==1).mean())
rna.var["mt"]=rna.var_names.str.startswith("MT-")
sc.pp.calculate_qc_metrics(rna,qc_vars=["mt"],inplace=True,percent_top=None,log1p=False)
ac=np.asarray(atac.X.sum(1)).ravel()
keep=(rna.obs.n_genes_by_counts>=200).values&(rna.obs.pct_counts_mt<20).values&(ac>=1000)
print("mito pct quantiles", rna.obs.pct_counts_mt.quantile([.5,.9,.99]).to_dict())
rna=rna[keep].copy(); raw=rna.X.copy()
sc.pp.normalize_total(rna,target_sum=1e4); sc.pp.log1p(rna)
sc.pp.highly_variable_genes(rna,n_top_genes=2000); sc.pp.pca(rna,n_comps=30,mask_var="highly_variable",random_state=0)
sc.pp.neighbors(rna,random_state=0); sc.tl.leiden(rna,resolution=1.0,random_state=0,flavor="igraph",n_iterations=2,directed=False)
genes=["MS4A1","CD79A","CD3E","CD8A","NKG7","GNLY","CD14","FCGR3A","LILRA4","PAX5","EBF1","SPIB","SPI1","CEBPA","CEBPB","CEBPD","TBX21","EOMES","IRF8"]
genes=[g for g in genes if g in rna.var_names]
det=pd.DataFrame({g:np.asarray((raw[:,rna.var_names.get_loc(g)]>0).todense()).ravel() for g in genes})
det["cl"]=rna.obs.leiden.values
t=det.groupby("cl").mean().round(2); t["n"]=det.groupby("cl").size()
pd.set_option("display.width",250); print(t)
print("overall detection", det[genes].mean().round(3).to_dict())
print(t[["MS4A1","CD14","FCGR3A","NKG7","LILRA4","PAX5","EBF1","SPIB","SPI1","CEBPA","CEBPB","TBX21","EOMES","n"]].to_string())
