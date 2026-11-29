"""One bounded Modal prediction job; scoring stays on the local CPU.

Upload frozen inputs to the existing ``ml4fg-final-evaluation`` Volume using
project-relative paths (``data/...`` and ``results/...``). Raw atac.h5ad is not
needed here. Upload the selection, its retained checkpoint, and the five fold
inputs listed by ``required_files`` excluding atac.h5ad. Then invoke ONE run:

  modal run scripts/final_modal_infer.py --selection results/final/.../model_selection.json \
      --fold 1 --model main_reg --seed 0

Download the snapshot's pbmc/foldN subtree afterwards and score locally with
final_evaluate.py --from-predictions. No uploads, image builds, or remote calls
occur merely by importing this file. The operator reserves each call against
the shared $30 ledger; the three initial calls have a combined $2 allocation.

API references (checked 2026-11-29): modal.com/docs/reference/modal.Image,
modal.com/docs/sdk/py/latest/App, modal.com/docs/guide/volumes, and
pytorch.org/get-started/previous-versions/ (2.9.1, CUDA 12.6).
"""
import hashlib
import json
import platform
import shutil
import time
from pathlib import Path

LOCAL_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path("/workspace/ml4fg-project")
VOLUME_ROOT = Path("/volume")
VOLUME_NAME = "ml4fg-final-evaluation"
TIMEOUT_SECONDS = 900


def relative_path(value):
    path = Path(value)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError("paths must be nonempty project-relative paths without '..'")
    return path


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_hash(root):
    root = Path(root)
    paths = sorted((root / "src/ml4fg").glob("*.py")) + [root / "pyproject.toml"]
    content = [(str(path.relative_to(root)), file_hash(path)) for path in paths]
    return hashlib.sha256(json.dumps(content).encode()).hexdigest()


def copy_verified(source, destination, expected):
    """Stage or publish one immutable file, refusing a conflicting existing copy."""
    source, destination = Path(source), Path(destination)
    if file_hash(source) != expected:
        raise ValueError(f"SHA-256 mismatch: {source}")
    if destination.exists():
        if file_hash(destination) != expected:
            raise ValueError(f"Refusing to replace conflicting file: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".modal-tmp")
    shutil.copyfile(source, temporary)
    if file_hash(temporary) != expected:
        raise ValueError(f"SHA-256 mismatch while copying: {source}")
    temporary.replace(destination)


def selected_run(selection, number, model, seed):
    from ml4fg import final_eval as F

    if selection.get("schema_version") != F.SCHEMA or selection["protocol"].get("status") != "frozen":
        raise ValueError("A frozen selection is required")
    F.check_protocol(selection["protocol"])
    if F.digest(selection["protocol"]) != selection["protocol_content_sha256"]:
        raise ValueError("Frozen protocol content hash mismatch")
    if F.source_fingerprints() != selection.get("source_sha256"):
        raise ValueError("Scientific source files differ from the frozen selection")
    present = [F.run_key(run) for run in selection["runs"]]
    if len(present) != len(set(present)):
        raise ValueError("Duplicate selected run")
    reference = {F.run_key(run) for run in F.REFERENCE} <= set(present)
    complete = {F.run_key(run) for run in selection["protocol"]["selected_for_budget"]} <= set(present)
    if (selection["reference_complete"], selection["selected_complete"], selection["descriptive_only"]) != (
            reference, complete, not reference or not complete):
        raise ValueError("Selection coverage flags disagree with its actual runs")
    matches = [run for run in selection["runs"]
               if (run["fold"], run["model"], run["seed"]) == (number, model, seed)]
    if len(matches) != 1:
        raise ValueError("Exactly one matching frozen run is required")
    return matches[0]


def execute_one(selection_relative, number, model, seed, selection_sha256, source_sha256):
    """Called remotely once. Validate, replay validation BCE, infer, and stage outputs."""
    import h5py
    import numpy as np
    import torch
    from ml4fg import final_eval as F
    from ml4fg.final_inference import infer_run, validation_replay
    from ml4fg.seqs import load_sequences

    started = time.monotonic()
    if F.ROOT != PROJECT_ROOT or source_hash(PROJECT_ROOT) != source_sha256:
        raise ValueError("Remote package path or source hash differs from the dispatched code")
    selection_relative = relative_path(selection_relative)
    selection_path = PROJECT_ROOT / selection_relative
    copy_verified(VOLUME_ROOT / selection_relative, selection_path, selection_sha256)
    selection = F.read_json(selection_path)
    run = selected_run(selection, number, model, seed)
    data = selection["data"][str(number)]
    for path in F.required_files(number):
        if path.name == "atac.h5ad":
            continue  # Per-cell target counts are used only by local scoring/ceilings.
        relative = path.relative_to(PROJECT_ROOT)
        expected = data["files"].get(str(relative))
        if not expected:
            raise ValueError(f"Missing frozen data hash: {relative}")
        copy_verified(VOLUME_ROOT / relative, path, expected)
    checkpoint_relative = relative_path(run["checkpoint_path"])
    copy_verified(VOLUME_ROOT / checkpoint_relative, PROJECT_ROOT / checkpoint_relative, run["checkpoint_sha256"])
    fold = F.load_fold(number, sequences=False)
    identity = F.fold_identity(fold, number)
    if identity != data["identity"] or identity != run["data_identity"]:
        raise ValueError("Frozen data/TF identity mismatch")
    with h5py.File(F.PROCESSED / "sequences.h5", "r") as seq:
        if seq["onehot"].shape != (len(fold["regions"]), 1344, 4):
            raise ValueError("Sequence shape mismatch")
        if not np.array_equal(seq["peak"][:].astype(str), fold["regions"].peak.astype(str)):
            raise ValueError("Sequence peak order mismatch")
    output = selection_path.parent / "pbmc" / f"fold{number}"
    name = f"{model}_s{seed}"
    paths = {"predictions": output / "preds" / f"{name}.npz",
             "metadata": output / f"{name}.metadata.json",
             "validation_replay": output / f"{name}.validation-replay.json"}
    provenance = {"model": model, "seed": seed, "fold": number, "data_identity": identity,
                  "checkpoint_sha256": run["checkpoint_sha256"], "selection_sha256": selection_sha256,
                  "protocol_sha256": selection["protocol_sha256"]}
    remote_paths = {key: VOLUME_ROOT / path.relative_to(PROJECT_ROOT) for key, path in paths.items()}
    present = {key: path.exists() for key, path in remote_paths.items()}
    if present["predictions"] != present["metadata"]:
        raise ValueError("An interrupted prediction/metadata pair exists; inspect before retrying")
    if present["predictions"]:
        metadata = F.read_json(remote_paths["metadata"])
        F.load_predictions(remote_paths["predictions"], metadata, fold, provenance)
        if metadata.get("validation_replay", {}).get("status") != "pass":
            raise ValueError("Existing predictions lack a passed validation replay")
        return {"status": "cached", "model": model, "seed": seed, "fold": number,
                "paths": {key: str(path.relative_to(PROJECT_ROOT)) for key, path in paths.items()}}
    if not torch.cuda.is_available():
        raise RuntimeError("The bounded remote function requires its requested GPU")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    fold["sequences"] = load_sequences()
    local_run = run | {"checkpoint_path": str(PROJECT_ROOT / checkpoint_relative)}
    audit = validation_replay(fold, local_run, device="cuda", tolerance=0.001)
    audit |= {"provenance": provenance, "source_sha256": source_sha256}
    F.write_once(paths["validation_replay"], audit)
    copy_verified(paths["validation_replay"], remote_paths["validation_replay"], file_hash(paths["validation_replay"]))
    if audit["status"] != "pass":
        return {"status": "validation_failed", "audit": audit,
                "elapsed_seconds": time.monotonic() - started}
    logits = infer_run(fold, local_run, device="cuda")
    metadata = F.save_predictions(paths["predictions"], logits, fold, provenance)
    metadata["validation_replay"] = audit
    metadata["runtime"] = {"python": platform.python_version(), "torch": torch.__version__, "device": "cuda",
                           "gpu": torch.cuda.get_device_name(), "source_sha256": source_sha256,
                           "elapsed_seconds": time.monotonic() - started,
                           "timeout_seconds": TIMEOUT_SECONDS, "cpu_limit": 2, "memory_limit_mib": 8192}
    F.write_once(paths["metadata"], metadata)
    for key in ("predictions", "metadata"):
        copy_verified(paths[key], remote_paths[key], file_hash(paths[key]))
    return {"status": "complete", "model": model, "seed": seed, "fold": number,
            "paths": {key: str(path.relative_to(PROJECT_ROOT)) for key, path in paths.items()},
            "runtime": metadata["runtime"], "validation_replay": audit}


# Pure helpers remain importable in the scientific environment without the Modal SDK.
try:
    import modal
except ImportError:
    modal = None

if modal is not None:
    app = modal.App("ml4fg-final-inference")
    volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)
    image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install("torch==2.9.1", index_url="https://download.pytorch.org/whl/cu126")
             .pip_install("numpy==2.5.5", "scipy==1.18.1", "pandas==3.1.1", "anndata==0.13.4",
                          "h5py==3.16.0", "scikit-learn==1.9.1")
             .add_local_dir(LOCAL_ROOT / "src", str(PROJECT_ROOT / "src"), copy=True,
                            ignore=["**/__pycache__/**", "**/*.pyc", "**/*.egg-info/**"])
             .add_local_file(LOCAL_ROOT / "pyproject.toml", str(PROJECT_ROOT / "pyproject.toml"), copy=True)
             .run_commands(f"python -m pip install --no-deps -e {PROJECT_ROOT}"))

    @app.function(image=image, gpu="T4", cpu=(2, 2), memory=(8192, 8192),
                  volumes={str(VOLUME_ROOT): volume}, timeout=TIMEOUT_SECONDS, startup_timeout=120,
                  retries=0, max_containers=1, min_containers=0, buffer_containers=0,
                  scaledown_window=2, single_use_containers=True)
    def infer_one(selection_relative: str, fold: int, model: str, seed: int,
                  selection_sha256: str, source_sha256: str):
        result = execute_one(selection_relative, fold, model, seed, selection_sha256, source_sha256)
        volume.commit()
        return result

    @app.local_entrypoint()
    def main(selection: str, fold: int, model: str, seed: int = 0):
        path = relative_path(selection)
        result = infer_one.remote(str(path), fold, model, seed, file_hash(LOCAL_ROOT / path), source_hash(LOCAL_ROOT))
        print(json.dumps(result, indent=2, allow_nan=False))
        if result["status"] not in ("complete", "cached"):
            raise RuntimeError("Validation replay failed; no test predictions were produced")


if __name__ == "__main__":
    raise SystemExit("Invoke with: modal run scripts/final_modal_infer.py --selection ... --fold ... --model ...")
