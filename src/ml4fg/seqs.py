import h5py
import numpy as np
import pandas as pd

from ml4fg.paths import PROCESSED

SEQ_LEN = 1344
BASES = "ACGT"
_LUT = np.zeros((256, 4), np.uint8)
for i, b in enumerate(BASES):
    _LUT[ord(b), i] = 1
    _LUT[ord(b.lower()), i] = 1


def windows(peaks: pd.DataFrame, chrom_sizes: dict[str, int], length: int = SEQ_LEN) -> pd.DataFrame:
    """`length` bp centred on each BED peak's midpoint; `inside` is False where the window passes a chromosome end."""
    mid = peaks["start"].values + (peaks["end"].values - peaks["start"].values) // 2
    out = peaks.copy()
    out["wstart"] = mid - length // 2
    out["wend"] = out["wstart"] + length
    out["inside"] = (out["wstart"] >= 0) & (out["wend"] <= out["chrom"].map(chrom_sizes))
    return out


def one_hot(seq: str) -> np.ndarray:
    """A, C, G, T columns in that order, either case; any other base (N) is all zeros."""
    return _LUT[np.frombuffer(seq.encode("ascii"), np.uint8)]


def decode(onehot: np.ndarray) -> str:
    idx = np.where(onehot.any(1), onehot.argmax(1), 4)
    return "".join("ACGTN"[i] for i in idx)


def load_sequences(directory=PROCESSED) -> np.ndarray:
    """The whole one-hot array in memory, rows in `regions.tsv.gz` order."""
    with h5py.File(directory / "sequences.h5", "r") as f:
        return f["onehot"][:]
