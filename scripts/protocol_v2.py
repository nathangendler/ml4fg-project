"""Write the draft data-v2 protocol (results/final/protocol-v2.json): per-(size, fold) input hashes and identities,
current source fingerprints, the pilot matrix and its caps. Rerun after a source change; a frozen protocol is never
rewritten."""
import sys

from ml4fg import final_eval as F, final_runs as R, final_v2 as V
from ml4fg.folds import FOLDS, load_fold
from ml4fg.paths import ROOT, fold_root

PATH = ROOT / "results/final/protocol-v2.json"
PILOT_VARIANTS = [{"data": "v2", "size": 30, "deviation": False},
                  {"data": "v2", "size": 30, "deviation": True},
                  {"data": "v2", "size": 10, "deviation": True}]
CAPS_HOURS = {"t4": {"main_reg": {"30": 4.0, "10": 6.0}, "adaln_reg": {"30": 4.0, "10": 6.0},
                     "xchrom_tf": {"30": 0.6, "10": 0.6}},
              "mps": {"main_reg": {"30": 7.4, "10": 11.1}, "adaln_reg": {"30": 7.4, "10": 11.1},
                      "xchrom_tf": {"30": 0.6, "10": 0.6}}}
CAPS_BASIS = ("t4 is the T4 that Modal and GCP runs train on; mps is the owner's Mac (Apple M5 Pro, MPS, fp32, where "
              "the T4 trains in fp16 autocast). The mps transformer caps are the t4 caps x 1.85 = 1 / 0.54, so a Mac run "
              "gets about the training pairs a T4 run gets: scripts/phase4_timing.py measured 6,556 vs 12,129 training "
              "pairs/s for main (0.54) and 10,463 vs 19,084 for adaln (0.55) on the Mac vs the T4 "
              "(results/phase4/timing_mps.json, 60 s timing windows; results/phase4/timing_t4.json, 150 s timing "
              "windows). xchrom_tf ran at 217,516 vs 214,332 (1.01), so its cap is unchanged.")


def data_entry(size, number):
    fold = load_fold(number, sequences=False, root=fold_root("v2", size, number))
    return {"files": {F.relative(path): F.sha256(path) for path in V.files(size, number)},
            "identity": F.fold_identity(fold, number)}


def build():
    pilot = [{"fold": 1, "model": model, "seed": 0, "variant": variant}
             for variant in PILOT_VARIANTS for model in V.MODELS]
    return {
        "schema_version": V.SCHEMA, "experiment_id": "pbmc-v2", "status": "draft", "frozen_at_utc": None,
        "previous_experiment": "pbmc-replication",
        "scope": "Data v2 (training-cell 1% peak and TF filters per fold) with and without the deviation-from-mean "
                 "option; a fold-1 seed-0 pilot chooses one variant on validation data, then the chosen variant runs "
                 "for all three models on folds 1 to 3.",
        "data": {f"size{size}/fold{number}": data_entry(size, number) for size in V.SIZES for number in FOLDS},
        "cell_atac": {"path": V.CELL_ATAC, "sha256": F.sha256(ROOT / V.CELL_ATAC),
                      "columns": "v2 regions.atac_index, a column among the raw matrix's Peaks features"},
        "selection": V.SELECTION,
        "pilot_matrix": pilot,
        "final_matrix": {"variant": None,
                         "choice": "After the pilot, the owner chooses one variant from validation per-region Pearson "
                                   "on the selection grid at each run's selected checkpoint; the chosen variant's "
                                   "fold-1 runs are the pilot runs. Filling `variant` declares every model on "
                                   "folds 1 to 3, seed 0, with it; manifests and checkpoint identities leave this "
                                   "field out of the protocol hash."},
        "caps_hours": CAPS_HOURS,
        "caps_basis": CAPS_BASIS,
        "training": {"patience": 10, "data_seed": 0, "max_passes": 50, "completion_rule": "budget_allowed",
                     "source_sha256": F.source_fingerprints()},
        "evaluation": {"grids": ["test_metacells_x_train_chroms", "test_metacells_x_chr8_chr9"],
                       "strata": ["combined", "seen", "heldout"],
                       "deviation_offsets": {"test_metacells_x_train_chroms": "observed training-metacell offset",
                                             "test_metacells_x_chr8_chr9": "sequence-only mean head"},
                       "baselines": "region mean, type mean and RNA nearest neighbours, refitted on each v2 fold",
                       "headline": "held-out stratum per-region Pearson, AUROC, auPR and BCE on both grids, the "
                                   "cross-fitted lineage contrast, and their ceilings"},
        "resources": {"gpu": "T4", "cpu": 2, "memory_gib": 8, "max_containers": 9,
                      "timeout": "ceil(max_hours x 3600) + 540 seconds",
                      "device_by_path": {"modal": "t4: gpu, cpu, memory_gib, max_containers and timeout",
                                         "gcp": "t4: the ml4fg-t4 VM",
                                         "local": "mps: the owner's Mac, scripts/local_pilot.py"}},
    }


def main():
    if PATH.exists() and F.read_json(PATH).get("status") != "draft":
        print(f"Refusing to rewrite a non-draft protocol: {PATH}", file=sys.stderr)
        return 2
    protocol = build()
    V.check_protocol(protocol)
    R.atomic_json(PATH, protocol)
    print(PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
