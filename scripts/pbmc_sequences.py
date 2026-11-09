import json

import anndata as ad
import h5py
import numpy as np
import pyfaidx

from ml4fg.paths import PROCESSED, RAW, RESULTS
from ml4fg.seqs import SEQ_LEN, one_hot, windows

atac = ad.read_h5ad(PROCESSED / "atac.h5ad", backed="r")
peaks = atac.var[["chrom", "start", "end"]].astype({"chrom": str}).reset_index(names="peak")
fasta = pyfaidx.Fasta(str(RAW / "hg38.fa"), as_raw=True, sequence_always_upper=False)
win = windows(peaks, {c: len(fasta[c]) for c in peaks.chrom.unique()})
win["atac_index"] = np.arange(len(win))
kept = win[win.inside].reset_index(drop=True)

onehot = np.zeros((len(kept), SEQ_LEN, 4), np.uint8)
for i, r in enumerate(kept.itertuples()):
    onehot[i] = one_hot(fasta[r.chrom][r.wstart:r.wend])
n_frac = float(1 - onehot.sum() / (len(kept) * SEQ_LEN))

with h5py.File(PROCESSED / "sequences.h5", "w") as f:
    f.create_dataset("onehot", data=onehot, chunks=(256, SEQ_LEN, 4), compression="lzf")
    for col in ["peak", "chrom"]:
        f.create_dataset(col, data=kept[col].astype(str).values.astype("S"))
    for col in ["wstart", "wend", "atac_index"]:
        f.create_dataset(col, data=kept[col].values.astype(np.int64))
    f.attrs["bases"] = "ACGT"
    f.attrs["seq_len"] = SEQ_LEN

summary = {
    "regions_in": int(len(win)),
    "regions_dropped_chrom_end": int((~win.inside).sum()),
    "regions_out": int(len(kept)),
    "n_base_fraction": n_frac,
    "regions_with_any_n": int((onehot.sum(2) == 0).any(1).sum()),
}
(RESULTS / "sequences.json").write_text(json.dumps(summary, indent=1) + "\n")
print(json.dumps(summary, indent=1))
