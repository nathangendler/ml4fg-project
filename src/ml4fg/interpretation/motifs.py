"""Pinned motif inputs and sequence-only labels for the frozen interpretation study.

These are nominal convolution-stem footprints, not the receptive fields after
DNA self-attention. A hit labels every footprint that contains the whole hit.
"""

import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np

SEQ_LEN = 1344
N_TOKENS = 28
SCANNER_VERSION = "1.9.4.1"
P_VALUE = 1e-4
PSEUDOCOUNT = 0.01
THRESHOLD_PRECISION = 2000


def token_intervals():
    """Half-open, input-clipped nominal footprints; token order is model order."""
    k = np.arange(N_TOKENS)
    return np.column_stack((np.maximum(0, -99 + 48 * k),
                            np.minimum(SEQ_LEN, 145 + 48 * k)))


def _validate_sequences(seqs):
    x = np.asarray(seqs)
    if x.ndim != 3 or x.shape[1:] != (SEQ_LEN, 4):
        raise ValueError("sequences must have shape (regions, 1344, 4)")
    if not np.isin(x, [0, 1]).all() or (x.sum(-1) > 1).any():
        raise ValueError("sequences must be A,C,G,T one-hot; all-zero bases encode N")
    return x


def sequence_background(seqs, *, chunk_size=1024):
    """ACGT proportions over all supplied windows, excluding N, counting overlaps.

    Pass the full retained-window ndarray or HDF5 dataset, not the analysis
    subset. Chunking bounds memory without changing the integer base counts.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    counts = np.zeros(4, dtype=np.int64)
    for start in range(0, len(seqs), chunk_size):
        counts += _validate_sequences(seqs[start:start + chunk_size]).sum((0, 1), dtype=np.int64)
    if (counts == 0).any():
        raise ValueError("background requires at least one observed base of each A,C,G,T")
    return counts / counts.sum()


def _pfm(matrix):
    raw = matrix["pfm"]
    pfm = np.asarray([raw[b] for b in "ACGT"] if isinstance(raw, dict) else raw, dtype=float)
    if (pfm.ndim != 2 or pfm.shape[0] != 4 or pfm.shape[1] < 1
            or not np.isfinite(pfm).all() or (pfm < 0).any() or (pfm.sum(0) <= 0).any()):
        raise ValueError("PFM must have four nonnegative finite ACGT rows and nonempty columns")
    return pfm


def load_matrix_map(manifest_path, *, root=None):
    """Verify pinned files and return {TF: [JASPAR metadata with PFM]}.

    Manifest file paths are repository-root relative. Explicitly excluded
    profiles (e.g. heterodimers requiring another TF) are never scanned.
    """
    root = Path(root) if root is not None else Path(__file__).resolve().parents[3]
    manifest = json.loads(Path(manifest_path).read_text())
    if manifest["schema_version"] != 1:
        raise ValueError("unsupported motif manifest schema")
    for path, digest in manifest["files"].items():
        if hashlib.sha256((root / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"motif input hash mismatch: {path}")
    result = {}
    for tf, entries in manifest["matrices"].items():
        result[tf] = []
        for entry in entries:
            if entry.get("status", "included") not in {"included", "excluded"}:
                raise ValueError("unknown matrix inclusion status")
            if manifest["files"].get(entry["path"]) != entry["sha256"]:
                raise ValueError("matrix hash differs from file manifest")
            matrix = json.loads((root / entry["path"]).read_text())
            if (matrix["matrix_id"] != entry["id"] or tf not in matrix["name"].split("::")
                    or matrix["collection"] != "CORE"
                    or not any(s["tax_id"] == 9606 for s in matrix["species"])):
                raise ValueError(f"matrix identity/species mismatch: {entry['id']}")
            _pfm(matrix)
            if entry.get("status", "included") == "included":
                if matrix["name"] != tf:
                    raise ValueError("heterodimer profiles require explicit exclusion")
                result[tf].append(matrix)
    return result


def _gc(x):
    total = x.sum(axis=(-2, -1))
    gc = x[..., 1:3].sum(axis=(-2, -1))
    return np.divide(gc, total, out=np.full(total.shape, np.nan), where=total > 0)


def gc_bins(gc):
    """Width-0.05 bins 0..19; GC=1 belongs to bin19, no known bases to -1."""
    gc = np.asarray(gc, dtype=float)
    if ((gc[np.isfinite(gc)] < 0) | (gc[np.isfinite(gc)] > 1)).any():
        raise ValueError("GC proportions must lie in [0, 1]")
    out = np.full(gc.shape, -1, dtype=np.int8)
    ok = np.isfinite(gc)
    out[ok] = np.minimum(np.floor(gc[ok] * 20 + 1e-12).astype(int), 19)
    return out


def scan_sequences(seqs, matrix_map, background, *, pvalue=P_VALUE,
                   pseudocount=PSEUDOCOUNT, threshold_precision=THRESHOLD_PRECISION):
    """Scan both strands with MOODS; return TF unions plus matching covariates.

    `matrix_map` is returned by `load_matrix_map`. Each profile/strand has its
    own threshold under the same frozen background. Any hit crossing N is
    discarded, even if the scanner's ambiguity handling would accept it.
    Arrays follow the input region order. Missing TF matrices are an error.
    """
    import MOODS.scan
    import MOODS.tools

    if importlib.metadata.version("MOODS-python") != SCANNER_VERSION:
        raise RuntimeError(f"interpretation requires MOODS-python=={SCANNER_VERSION}")
    x = _validate_sequences(seqs)
    bg = np.asarray(background, dtype=float)
    if bg.shape != (4,) or not np.isfinite(bg).all() or (bg <= 0).any() or not np.isclose(bg.sum(), 1):
        raise ValueError("background must contain four positive ACGT proportions summing to one")
    if not 0 < pvalue < 1 or not np.isfinite(pseudocount) or pseudocount <= 0:
        raise ValueError("pvalue must lie in (0,1) and pseudocount must be positive")
    if (not np.isfinite(threshold_precision) or threshold_precision <= 0
            or int(threshold_precision) != threshold_precision):
        raise ValueError("threshold precision must be a positive integer")
    if not matrix_map or any(not matrices for matrices in matrix_map.values()):
        raise ValueError("every requested TF must have at least one available matrix")
    intervals = token_intervals()
    region_gc = _gc(x)
    token_gc = np.stack([_gc(x[:, lo:hi]) for lo, hi in intervals], axis=1)
    region_labels = {tf: np.zeros(len(x), bool) for tf in matrix_map}
    token_labels = {tf: np.zeros((len(x), N_TOKENS), bool) for tf in matrix_map}
    pwms, thresholds, identities, settings = [], [], [], []
    for tf, matrices in matrix_map.items():
        for matrix in matrices:
            pfm = _pfm(matrix)
            for strand, oriented in (("+", pfm), ("-", pfm[::-1, ::-1])):
                # Recompute reverse-strand log odds against the forward genome
                # background: reversing a PWM is wrong for asymmetric bg.
                pwm = MOODS.tools.log_odds(oriented.tolist(), bg.tolist(), pseudocount)
                threshold = MOODS.tools.threshold_from_p_with_precision(
                    pwm, bg.tolist(), pvalue, float(threshold_precision), 4)
                pwms.append(pwm)
                thresholds.append(threshold)
                identities.append((tf, pfm.shape[1]))
                settings.append({"tf": tf, "matrix_id": matrix["matrix_id"],
                                 "strand": strand, "threshold": float(threshold)})
    scanner = MOODS.scan.Scanner(7)
    scanner.set_motifs(pwms, bg.tolist(), thresholds)
    alphabet = np.frombuffer(b"ACGTN", dtype="S1")
    for row, seq in enumerate(x):
        known = seq.any(1)
        sequence = alphabet[np.where(known, seq.argmax(1), 4)].tobytes().decode("ascii")
        missing = np.r_[0, np.cumsum(~known)]
        for (tf, width), matches in zip(identities, scanner.scan(sequence)):
            for hit in matches:
                start, end = hit.pos, hit.pos + width
                if start < 0 or end > SEQ_LEN or missing[end] != missing[start]:
                    continue
                region_labels[tf][row] = True
                token_labels[tf][row] |= (intervals[:, 0] <= start) & (end <= intervals[:, 1])
    k = np.arange(N_TOKENS)
    return {"region_labels": region_labels, "token_labels": token_labels,
            "region_gc": region_gc, "token_gc": token_gc,
            "region_gc_bins": gc_bins(region_gc), "token_gc_bins": gc_bins(token_gc),
            "token_lengths": np.diff(intervals, axis=1).ravel(),
            "edge_class": np.where(-99 + 48 * k < 0, 0, np.where(145 + 48 * k > SEQ_LEN, 2, 1)),
            "token_intervals": intervals,
            "scanner": {"package": "MOODS-python", "version": SCANNER_VERSION,
                        "pvalue_per_profile_per_strand": pvalue,
                        "pseudocount_per_column": pseudocount,
                        "threshold_precision": threshold_precision,
                        "background_acgt": bg.tolist(), "log_base": "natural",
                        "thresholds": settings}}


def motif_similarity(matrix_a, matrix_b, *, minimum_overlap_fraction=0.8):
    """Maximum aligned probability-PFM Pearson over both strands and offsets.

    This descriptive sequence-only screen is not a motif-similarity p-value.
    It requires >=80% of the shorter profile and compares flattened ACGT
    probabilities. Uniform profiles cannot establish dissimilarity.
    """
    if not 0 < minimum_overlap_fraction <= 1:
        raise ValueError("minimum overlap fraction must lie in (0, 1]")
    a, b = _pfm(matrix_a), _pfm(matrix_b)
    a, b = a / a.sum(0), b / b.sum(0)
    na, nb = a.shape[1], b.shape[1]
    minimum = int(np.ceil(min(na, nb) * minimum_overlap_fraction))
    best = None
    for strand, candidate in (("+", b), ("-", b[::-1, ::-1])):
        for offset in range(-nb + minimum, na - minimum + 1):
            lo, hi = max(0, offset), min(na, offset + nb)
            u, v = a[:, lo:hi].ravel(), candidate[:, lo - offset:hi - offset].ravel()
            if np.std(u) == 0 or np.std(v) == 0:
                continue
            score = float(np.corrcoef(u, v)[0, 1])
            if best is None or score > best["pearson"]:
                best = {"pearson": score, "offset": offset, "strand": strand,
                        "overlap": hi - lo}
    if best is None:
        raise ValueError("uniform motifs cannot establish dissimilarity")
    return best
