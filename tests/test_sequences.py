import json

import h5py
import numpy as np
import pandas as pd
import pytest

from ml4fg.paths import PROCESSED, RESULTS
from ml4fg.seqs import SEQ_LEN, decode, one_hot, windows

SEQS = PROCESSED / "sequences.h5"

# hg38 bases from the UCSC Genome Browser (api.genome.ucsc.edu getData/sequence), lower case = soft-masked.
UCSC = {
    ("chr11:47378132-47379053", 47377920): {0: "CCCTTCCCATCCAGGGGACCGGCC", 660: "TGGGGTGACATCACCGCCCCAACC", 1320: "CCTGGTTTACAAACCTTTCTTGCC"},
    ("chr5:140634721-140635611", 140634494): {0: "tttttttttgagactgagtttggc", 660: "CAAGAAGGCTCATCACTGCCCCCT", 1320: "GCCCTGTACAAGACAGGACATGGG"},
    ("chr9:37034070-37034888", 37033807): {0: "GGACTGATGCAGAAGTGTGTGAAC", 660: "AGCAGCAGTGCTGCTGCCGCGCCG", 1320: "CAGACACCTTACCCCGGCCCATAA"},
    ("chr11:118304260-118305159", 118304037): {0: "taaaaataaaaataatacttacct", 660: "CCAGAGGCCTCTCTACTTCCTGTG", 1320: "GATACTTGCGTCCAAACTCTGCAC"},
    ("chr16:28930433-28931331", 28930210): {0: "ATATTTTTTTAAATAATAATATAT", 660: "GTAGGGAGGGTCCCCTGGGGCTTG", 1320: "gcaacctccgcctcctggtttcca"},
}


def test_one_hot_uppercases_and_zeroes_n():
    x = one_hot("ACgtNa")
    assert x.tolist() == [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 0], [1, 0, 0, 0]]
    assert decode(x) == "ACGTNA"


def test_windows_centre_and_chromosome_ends():
    peaks = pd.DataFrame({"chrom": ["chr1", "chr1", "chr1"], "start": [10_000, 100, 9_000], "end": [10_877, 900, 9_900]})
    w = windows(peaks, {"chr1": 10_000})
    assert w["wstart"].tolist() == [10_438 - 672, 500 - 672, 9_450 - 672]
    assert (w["wend"] - w["wstart"] == SEQ_LEN).all()
    assert w["inside"].tolist() == [False, False, False]
    w = windows(peaks, {"chr1": 20_000})
    assert w["inside"].tolist() == [True, False, True]


@pytest.mark.skipif(not SEQS.exists(), reason="run scripts/pbmc_sequences.py")
@pytest.mark.parametrize("key", list(UCSC), ids=[k[0] for k in UCSC])
def test_loci_match_ucsc(key):
    peak, wstart = key
    with h5py.File(SEQS, "r") as f:
        i = int(np.where(f["peak"][:].astype(str) == peak)[0][0])
        assert f["wstart"][i] == wstart
        seq = decode(f["onehot"][i])
    assert len(seq) == SEQ_LEN
    for off, bases in UCSC[key].items():
        assert seq[off : off + len(bases)] == bases.upper()


@pytest.mark.skipif(not SEQS.exists(), reason="run scripts/pbmc_sequences.py")
def test_sequence_counts_recorded():
    s = json.loads((RESULTS / "sequences.json").read_text())
    with h5py.File(SEQS, "r") as f:
        assert f["onehot"].shape == (s["regions_out"], SEQ_LEN, 4)
        assert s["regions_out"] + s["regions_dropped_chrom_end"] == s["regions_in"]
        assert (np.diff(f["atac_index"][:]) > 0).all()
    assert 0 <= s["n_base_fraction"] < 0.01


@pytest.mark.skipif(not SEQS.exists(), reason="run scripts/pbmc_sequences.py")
def test_rows_align_with_atac_and_hg38():
    import anndata as ad
    import pyfaidx

    from ml4fg.paths import RAW

    atac = ad.read_h5ad(PROCESSED / "atac.h5ad", backed="r")
    fasta = pyfaidx.Fasta(str(RAW / "hg38.fa"), as_raw=True)
    with h5py.File(SEQS, "r") as f:
        peak = f["peak"][:].astype(str)
        chrom = f["chrom"][:].astype(str)
        wstart, wend, atac_index = f["wstart"][:], f["wend"][:], f["atac_index"][:]
        assert (atac.var_names[atac_index] == peak).all()
        assert (wend - wstart == SEQ_LEN).all()
        rows = np.sort(np.random.default_rng(0).choice(len(peak), 500, replace=False))
        onehot = f["onehot"][rows]
    for x, i in zip(onehot, rows):
        assert (x == one_hot(fasta[chrom[i]][int(wstart[i]) : int(wend[i])])).all(), peak[i]
