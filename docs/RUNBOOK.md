# Runbook

This file holds the operating detail for every phase of the project. [The README](../README.md) is the short version. Run every command from the repository root. A path in code font is relative to the repository root.

## Scope and status at the replication milestone

Predict whether a DNA region is open in a cell group from its 1,344 bp sequence and the group's TF expression, using cross-attention from DNA tokens to TF tokens. The implemented comparisons use PBMC 10k multiome, with TF-input XChrom (late fusion), an adaLN control, an RNA nearest-neighbour lookup and mean baselines on their supported grids. The adopted $30 Modal scope defers bone marrow (GSE194122), standalone scBasset and additional training seeds. [The scope and evidence inventory](FINAL_SCOPE.md) records the completed nine-run three-fold comparison and controlled interpretation, with verified figures and explicit limitations. The evidence is ready for paper writing; the PDF and rubric/layout review remain next. The historical full plan is `docs/PLAN.md`; dated amendments are in `docs/DECISIONS.md`.

## Environment

Apple-silicon Mac (arm64), conda:

```
conda env create -f environment.yml
conda activate ml4fg
```

This installs the `ml4fg` package from `src/` in editable mode.

For an exact reproduction of the Mac build, create the env from the lock file instead, then install the package from the repo root:

```
conda create -n ml4fg --file env/ml4fg-osx-arm64.lock.txt
conda activate ml4fg
pip install -e .
```

The historical Linux GPU VM uses `env/ml4fg-linux-cuda.yml`. The restored local Python 3.12 environment is `.venv`; final CPU dependencies are pinned in `env/final-eval-cpu-requirements.txt`, and the current Modal CUDA image uses `env/modal-requirements.txt`.

The XChrom parity check (step 2.4) also needs the original TensorFlow code's env, `conda env create -f env/xchrom-tf.yml` (named `xchrom-tf`); `python -I scripts/xchrom_parity.py` runs it through `conda run`.

## Final PBMC evaluation

The completed fold-1 / seed-0 snapshot, numerical results, coverage limits and cost are in [the final test summary](../results/final/SUMMARY.md). It evaluates all three recovered models. The replication and uncertainty workflow below reuses those saved predictions.

The report figure is available as [PNG](../figures/final/pbmc_fold1_test.png) and [SVG](../figures/final/pbmc_fold1_test.svg). Regenerate it directly from the frozen JSON with `.venv/bin/python scripts/plot_final_evaluation.py`.

`scripts/final_evaluate.py` evaluates frozen validation-selected checkpoints on test metacells and training chromosomes or chr8/chr9. It never trains. The original validation scripts and midpoint results remain unchanged. `results/final/protocol.json` declares the selected runs and the full 27-run reference; a reduced snapshot is descriptive only.

Use Python >=3.12 with the scientific dependencies and `pip install --no-deps -e .`. The verified CPU scoring environment is pinned in `env/final-eval-cpu-requirements.txt`; `results/final/local_runtime.json` records the runtime. All three processed PBMC folds and the three selected original checkpoints have been restored and verified locally; another checkout must recover these ignored files first. `results/phase7/pbmc-final/run_manifest.json` records their expected SHA-256 hashes, ordered-data identity, source locations and matching historical reports. Preflight reports missing files or mismatches with exit code 2 and never computes test scores.

```bash
.venv/bin/python -I scripts/final_evaluate.py --protocol results/final/protocol.json --runs results/phase7/pbmc-final/run_manifest.json --preflight
.venv/bin/python -I scripts/final_evaluate.py --protocol results/final/protocol.json --runs results/phase7/pbmc-final/run_manifest.json --freeze-selection --snapshot evaluation-2026-11-29
.venv/bin/python -I scripts/final_evaluate.py --selection results/final/experiments/pbmc-final/snapshots/evaluation-2026-11-29/model_selection.json --fold 1 --device cpu
```

Selection copies checkpoints into the snapshot before rotation can remove them, binds the exact source and data hashes, and loads `best_state` strictly. Conflicting frozen outputs fail rather than overwrite. `--allow-incomplete` explicitly permits missing selected runs but cannot permit corrupt inputs or an empty selection. Additional planned runs need a new snapshot ID.

Each fold saves ignored float32 logits in `preds/`, tracked metadata with identity/hash checks, `evaluation.json`, and long-form `scores.tsv`. Use the same evaluation command with `--from-predictions` to regenerate scores without checkpoints or GPU inference. Inputs still require their recorded hashes. Results include combined, seen-type and held-out strata, training-defined variable regions, cross-fitted lineage contrasts and member-cell ceilings. RNA-neighbour k is chosen on validation only; mean baselines on unseen chromosomes are labelled oracles. The separate replication plan owns confidence intervals and any model-superiority claim.

To regenerate the completed snapshot locally (no Modal spending), keep the ignored data and prediction files and use the source commit containing its frozen fingerprints:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -I scripts/final_evaluate.py --selection results/final/experiments/pbmc-final/snapshots/evaluation-2026-11-29/model_selection.json --fold 1 --from-predictions
```

`scripts/final_modal_infer.py` is the optional bounded GPU adapter: one frozen run per invocation, historical validation replay before test access, a 900-second T4 timeout, and no automatic retry. It requires a temporary `ml4fg-final-evaluation` volume containing the manifest's required data, frozen checkpoint, protocol and selection paths, then writes predictions back to that volume for download. Check the cumulative `results/phase7/modal_usage.json` budget before dispatching. The completed snapshot's temporary volume has been deleted after all outputs were verified locally.

The focused regression suite is:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest -q tests/test_final_eval.py tests/test_final_artifacts.py tests/test_final_inference.py tests/test_final_modal_infer.py tests/test_baselines.py tests/test_metrics.py tests/test_midcourse_table.py
```

## PBMC replication and uncertainty

`scripts/final_runs.py` runs the regularized cross-attention, adaLN and TF-input XChrom models on any PBMC fold. The original trainers and validation checkpoint rule are unchanged. The new [replication protocol](../results/final/protocol-replication.json) keeps preprocessing fixed and separates the selected budget tier from the 27-run reference inventory. A draft protocol permits scratch pilots; production training requires a frozen protocol and explicit resources.

The frozen T4 workload selects **nine seed-0 runs across all three folds**: reuse the three completed fold-1 runs and train six new runs on folds 2 and 3. The other **18 reference runs at seeds 1 and 2 are deferred**. The finite queue launched at 23:46 UTC on 2026-11-29; all training, test evaluation, paired comparisons and full replay completed by 08:03 UTC on December 1. The completed ten-step T4 pilot supplies throughput measurements; the L4 attempt never obtained a worker, so it supplies no throughput evidence. Selection uses cost and coverage, without test-performance-based allocation.

The six runs have **24 bounded chunks and 18.15 cumulative training-loop hours** in total. Their maximum training reservations are **$19.3321032**; prior evaluation, both failed pilots and the successful pilot, $5 retained for inference/interpretation, and $3 contingency bring the planned total to **$28.27399634 of the cumulative $30 cap**. [The active budget](BUDGET.md) gives every run's cap and timeout schedule. These are budget-censored runs; nine-run coverage remains descriptive and does not measure training-seed uncertainty or enable the full 27-run claim.

```bash
.venv/bin/python -I scripts/final_runs.py --protocol results/final/protocol-replication.json --dry-run
.venv/bin/python -I scripts/final_runs.py --protocol results/final/protocol-replication.json --check-manifest
.venv/bin/python -I scripts/final_runs.py --protocol results/final/protocol-replication.json --check-budget
```

Run the dry-run command after the budget tier is frozen. Repeating it preserves measured run states. A report alone cannot mark a run complete: the audit requires its matching checkpoint, validation history, dimensions, and hashes. New checkpoints have identity sidecars binding the fold, model, seed, TF order, inputs, scientific settings and source. `--resume` is explicit and fails if no compatible checkpoint is available; resource extensions cannot change that identity. CPU smoke tests use `--smoke 1 --dir data/smoke/<unique-name> --fold 2 --model main_reg`, isolated from real results.

`--check-manifest` audits the available checkpoints under the budget-allowed rule; an intermediate time-capped checkpoint can pass that audit. The fixed campaign is complete only when the finalizer verifies every terminal queue event and every run's final cumulative cap or valid patience/backstop. Do not manually freeze a selection while the queue is still running.

`scripts/modal_final.py` supplies the pinned CUDA runtime and persistent volume. Its job JSON specifies exact source/input hashes, one T4/L4 GPU, two CPU cores, 8 GiB RAM, and a bounded timeout. Before invocation, the job's reservation must exactly match the single running reservation in `results/phase7/modal_usage.json`. Pilot mode runs ten scratch steps per model plus full chr16 validation; production mode runs one model with a cumulative training-hour cap. Every checkpoint save commits to the volume and records its receipt. Recover the latest two checkpoint files and identity sidecar before resuming. No automatic retry is configured, and failed calls retain their budget liability.

`scripts/replication_queue.py` executes only a fixed, frozen list of already reserved jobs, one worker at a time. `scripts/replication_dispatch.py` downloads and verifies each immutable job outcome, report, identity sidecar and latest two checkpoints before updating the manifest and ledger. Any failed or interrupted step stops for explicit reconciliation. Once the new selection is frozen, `scripts/reuse_final_predictions.py --source-selection <original-selection.json> --selection <new-selection.json>` verifies checkpoint/data/endpoint provenance and copies the old fold-1 NPZ files byte for byte; it performs no inference or scoring and preserves the original snapshot.

The finite finalizer and guarded recovery completed the nine-run selection, reused the three old predictions unchanged, collected the six new models, scored folds 2/3, and ran two complete CPU bootstrap passes with byte-identical results. Both task-owned temporary volumes were removed after local artifact verification. See [the three-fold summary](../results/final/experiments/pbmc-replication/snapshots/replication-2026-11-30/SUMMARY.md), [figure](../figures/final/replication-2026-11-30/pbmc_three_fold_test.png), [replication record](../results/final/REPLICATION.md) and [completion verification](../results/final/replication-completion-verification.json). Do not restart the completed controllers.

The uncertainty command reads existing prediction files and never runs models:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -I scripts/final_compare.py --protocol results/final/protocol.json --selection results/final/experiments/pbmc-final/snapshots/evaluation-2026-11-29/model_selection.json
```

It verifies the frozen data, source, checkpoint identities, ordered unit/region IDs and prediction hashes, averages probabilities over exact matched seeds, and runs the registered 10,000 paired bootstrap replicates. JSON/TSV outputs live in the snapshot's `uncertainty/` directory and cannot be overwritten by conflicting results. A separate `--diagnostic --output data/recovery_reports/timing.json` uses 100 replicates only for timing. Missing selected predictions fail unless `--allow-incomplete` is explicit. Reduced reference coverage always remains descriptive, with no overall model-superiority claim.

The combined focused budget/runner/comparison/Modal/dispatcher/queue/reuse/finalizer/summary suite passed **113 tests in 30.28 seconds**, including 13 queue tests, 11 dispatcher tests, six prediction-reuse tests, 16 finalizer tests and nine summary tests. The full repository suite has not been rerun for this replication milestone. The existing fold-1 bootstrap completed two full, byte-identical passes. New training, inference, all six three-fold comparisons and their exact regeneration are complete. Nine figure tests passed; the real figure passed visual review and exact rerender. The original failed calls and their conservative costs remain preserved.

## Data v2 runs

The final experiments train the three models on data v2 (`data/processed/pbmc_v2/size{30,10}/fold{k}`), with or without the deviation-from-mean option. [The v2 protocol](../results/final/protocol-v2.json) is frozen. Its `status` is `frozen` and its `frozen_at_utc` is 2026-12-12. `scripts/protocol_v2.py` wrote it as a draft and refuses to rewrite a protocol that is not a draft. Each run carries a variant (`data`, metacell `size`, `deviation`) that its run key, checkpoint paths and identity include. Checkpoints are chosen on validation metacells x a fixed subset of 8,000 training-chromosome regions, not chr16, and each evaluation also logs the per-region Pearson on that grid. The pilot matrix is fold 1, seed 0; the owner then fills `final_matrix.variant`, which declares that variant for every model on folds 1 to 3.

```bash
.venv/bin/python -I scripts/protocol_v2.py
.venv/bin/python -I scripts/final_runs.py --protocol results/final/protocol-v2.json --dry-run
```

After the runs, freeze a selection and score each (size, fold) on the replication's grids and strata. Each run's selection BCE is replayed before its test predictions; deviation models predict training chromosomes with the observed offset and chr8/chr9 with the mean head. Ceilings use the raw 10x matrix through v2's `atac_index`. `--summary` writes the held-out lineage headline table to the snapshot's `SUMMARY.md`.

```bash
.venv/bin/python -I scripts/final_evaluate.py --protocol results/final/protocol-v2.json --runs results/phase7/pbmc-v2/run_manifest.json --freeze-selection --snapshot <id>
.venv/bin/python -I scripts/final_evaluate.py --selection results/final/experiments/pbmc-v2/snapshots/<id>/model_selection.json --size 30 --fold 1
.venv/bin/python -I scripts/final_evaluate.py --selection results/final/experiments/pbmc-v2/snapshots/<id>/model_selection.json --summary
```

`scripts/v2_jobs.py` writes one schema-2 Modal job per pilot run (one T4, two CPU cores, 8 GiB, timeout from the run's cap) and prints each job's maximum cost and whether the ledger would admit them. It reserves and dispatches nothing. Up to nine jobs may run at once.

The pilot runs on the Google Cloud T4 VM `ml4fg-t4` instead, one run at a time. `scripts/gcp_pilot.py launch` is a dry run: it checks that the protocol is frozen, that its source fingerprints match HEAD, the v2 input hashes, that the store holds no earlier plan's `driver/status.json` (a new plan needs a new `--store` prefix), and the credit ledger `results/phase7/gcp_usage.json` ($30 cap, worst case per plan), then prints every command. `--execute` uploads the code archive, inputs and plan to `gs://ml4fg-scatac-runs/pbmc-v2`, admits the plan, sets the VM to STANDARD provisioning with no run limit and checks it, writes a startup script that powers each boot off after 15 minutes unless the driver moves that deadline, counts the start in the ledger, starts the VM, waits for ssh and starts `scripts/gcp_driver.py` over IAP ssh. If a step after the start fails, or the launcher gets Ctrl-C, SIGTERM or SIGHUP, it stops the VM. The driver trains each run through `scripts/final_runs.py --run KEY --reservation FILE`, copies checkpoints and reports to the bucket, kills a run that outlives its reservation, resumes after a restart and powers the VM off at the end or on error. `collect` brings the reports and checkpoints back into the paths above and records the measured VM hours. It closes the plan only when the driver completed, or with `--final`, and only once the VM is TERMINATED.

```bash
.venv/bin/python -I scripts/gcp_pilot.py launch
.venv/bin/python -I scripts/gcp_pilot.py collect --plan-id <plan id>
```

After a host maintenance stop, a failed run or a failed launch, the plan stays admitted. `launch --restart <plan id> --execute` runs the start commands again under the admitted worst case; the driver skips finished runs and resumes the partial one. A restart does not re-check credit, and each start the driver never recorded adds 0.3 VM hours ($0.17) beyond the admitted worst case. To give up on a plan, stop the VM and run `collect --plan-id <plan id> --final`. That closes it at the driver's measured sessions plus 0.3 VM hours for each start the driver never recorded, and works when the store has no driver status at all.

The startup script stays in the VM's metadata after a plan closes, so any later boot, including a manual one, powers off after 15 minutes. Remove it before using the VM by hand: `gcloud compute instances remove-metadata ml4fg-t4 --project=ml4fg-scatac --zone=us-central1-a --keys=startup-script`.

The pilot can also run on the Mac's GPU (MPS, fp32), with no credit. `caps_hours` in the protocol has a `t4` table for Modal and GCP and an `mps` table for the Mac, whose transformer caps are 1.85 times longer (`caps_basis`). `scripts/local_pilot.py` trains every declared run one at a time: the nine pilot runs in the GCP order, then, once `final_matrix.variant` is filled, the six final runs on folds 2 and 3 (the two XChrom runs first, then main_reg and adaln_reg on fold 2, then on fold 3). The chosen variant's fold-1 runs are pilot runs and run once. The same command starts the final runs after the pilot: it skips the nine reported pilot runs. Each run goes through `scripts/final_runs.py --run KEY --device mps` with a local reservation at its `mps` cap, straight into the paths and v2 manifest above. It needs a frozen protocol and keeps the Mac awake (`caffeinate`) while it runs. Keep the Mac on power with the lid open, because closing the lid still sleeps it. `--dry-run` prints the plan and `--runs KEY ...` trains only those runs. Progress goes to `results/phase7/pbmc-v2/local-pilot/` (`pilot.log`, `status.json`, and each run's output under `logs/`). To stop it, press Ctrl-C or `kill` the `pid` in `status.json`; the run in progress is killed with its process group. To resume, start it again. A second start is refused, and changes nothing, while a runner or a run it started still holds `pilot.lock` in that directory, so after a `kill -9` of the runner, end its run (`pgrep -f scripts/final_runs.py`) before starting again. It skips runs whose report exists and resumes a partial run from its last checkpoint (at most 15 minutes of training lost). A run that fails twice, or outlives its cap plus 0.75 h, stops the runner.

```bash
/opt/anaconda3/envs/ml4fg/bin/python -I scripts/local_pilot.py --dry-run
mkdir -p results/phase7/pbmc-v2/local-pilot
nohup /opt/anaconda3/envs/ml4fg/bin/python -I scripts/local_pilot.py >> results/phase7/pbmc-v2/local-pilot/nohup.out 2>&1 &
```

After a few seconds, run `tail results/phase7/pbmc-v2/local-pilot/nohup.out`; this works on a first start and on a restart. A `local pilot stopped:` line at the end means the runner refused, and the line says why (a draft protocol, an unknown `--runs` key, a failed protocol check, or a runner already going). A running pilot writes its `start ...` or `resume ...` lines there instead. The redirect appends, so a refused restart keeps a live runner's earlier output.

## Controlled TF interpretation

The final three-fold controlled analysis is complete: see [findings](../results/interpretability/pbmc-controlled-2026-11-30/FINDINGS.md), [tables](../results/interpretability/pbmc-controlled-2026-11-30/README.md) and [verification](../results/interpretability/pbmc-controlled-2026-11-30/verification.json). All 25 eligible interventions are present, both figures passed visual review, and eight saved outputs regenerate byte for byte. It lives in `src/ml4fg/interpretation/`, preserving the frozen top-level training and evaluation sources. It does not repeat the existing predictive evaluation or bootstrap comparisons. Paired baseline/intervention inference is a separate, focused analysis of `main_reg` seed 0 in each selected fold.

[The input manifest](../results/interpretability/inputs/manifest.json) pins exact human JASPAR 2026 profiles, TFClass membership and scanner settings. SPI1, CEBPA, PAX5 and TBX21 receive singleton and trained-member group interventions; REST is the sequence-validated **singleton negative control**, not a TFClass family knockout. PAX5 and its anchored group are unavailable in fold 1. The final scope is all test metacells and 256 chr8/chr9 regions selected by SHA-256 of peak ID before inspecting intervention effects. Each intervention has 32 controls matched on the number of expressed trained keys removed. Confidence intervals use 1,000 paired whole-metacell/whole-region resamples with matching repeated in every replicate. These are descriptive model sensitivities and attention associations, not causal effects or binding evidence.

Install the local scanner without changing the remote training environment:

```bash
CC=gcc CXX=g++ .venv/bin/python -m pip install --require-hashes --no-deps -r env/interpretability-requirements.txt
```

The [completed validation check](../results/interpretability/validation-sanity-v4-2026-11-30/verification.json) uses the original fold-1 checkpoint, 32 chr16 regions and four validation metacells. All **91 focused tests and both planted-motif tests passed**; saved tables, statistics, summary, report text and PNGs regenerate byte for byte. The plots explicitly identify validation-only results. The original preparation command was:

```bash
.venv/bin/python -I scripts/interpretability.py prepare --selection results/final/experiments/pbmc-final/snapshots/evaluation-2026-11-29/model_selection.json --analysis-id validation-sanity-v4-2026-11-30 --grid val --n-regions 32 --unit-limit 4
```

The following commands document the completed final workflow. Do not repeat preparation or inference for this existing frozen analysis; use the reporting-only regeneration command below. The `validate`, `scan`, `run` and `report` commands also apply to the validation specification by substituting its path. `run` is local CPU inference; these commands do not launch Modal jobs.

```bash
.venv/bin/python -I scripts/interpretability.py prepare --selection results/final/experiments/pbmc-replication/snapshots/replication-2026-11-30/model_selection.json --analysis-id pbmc-controlled-2026-11-30 --n-regions 256
.venv/bin/python -I scripts/interpretability.py validate --spec results/interpretability/pbmc-controlled-2026-11-30/analysis_spec.json
.venv/bin/python -I scripts/interpretability.py scan --spec results/interpretability/pbmc-controlled-2026-11-30/analysis_spec.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -I scripts/interpretability.py run --spec results/interpretability/pbmc-controlled-2026-11-30/analysis_spec.json --device cpu
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -I scripts/interpretability.py report --spec results/interpretability/pbmc-controlled-2026-11-30/analysis_spec.json
```

Specifications, tables, summaries and provenance are tracked under `results/interpretability/<analysis-id>/`; large scan/inference arrays remain in ignored `data/processed/interpretability/<analysis-id>/`. Figures go to `figures/interpretability/<analysis-id>/`. Regenerate figures from completed tables, without inference or another bootstrap, with `make interpret-figures PY='.venv/bin/python -I'`; set `INTERPRET_SPEC=results/interpretability/validation-sanity-v4-2026-11-30/analysis_spec.json` for validation figures. Conflicting frozen inputs or outputs fail rather than overwrite. See [Plan 003](../plans/003-controlled-tf-interpretability.md) for the completed verification gates.

The completed GPU run used `.venv/bin/python -I scripts/interpret_dispatch.py --spec results/interpretability/pbmc-controlled-2026-11-30/analysis_spec.json --modal scripts/modal_detached.sh` with `ML4FG_MODAL_CLI=<path to modal> MODAL_TRACEBACK=1`. The dispatcher requires the completed replication selection, no other paid worker, a fresh official-price record at `results/interpretability/pricing-YYYY-MM-DD.json`, and sufficient shared inference allocation. It reserves one T4 worker for at most 3,600 seconds (at the recorded rates, at most $0.8756908 including CPU/RAM/startup/overhead), verifies collected outputs before deleting its own volume, and refuses ambiguous retries. Scanning, bootstrap and plotting stay local. Do not execute both CPU and GPU inference on the same frozen analysis.

## Tests

```
make test
```

The synthetic overfit test is marked `slow` (about 6 minutes on MPS for both models); `python -m pytest -m 'not slow' tests/` skips it. Tests write their measured results to `results/trackM/` only when `ML4FG_WRITE_RESULTS=1` is set; without it they leave tracked files alone.

## Data

Raw and processed data live under `data/` and are not tracked. `data_manifest.tsv` lists each raw file with its download URL, size and SHA-256; download each to the path in its `file` column. `python -I scripts/fetch_data.py` downloads any missing file, checks size and SHA-256, decompresses `hg38.fa.gz` to `data/raw/hg38.fa` and unzips the XChrom archive to `data/raw/xchrom/2_cross_samples/`. `bench/data_facts.py` recomputes the dataset counts in section 3 of the plan from `data/raw/`:

```
python -I bench/data_facts.py data/raw data/facts.json
```

## Phase 1 pipeline (Mac only)

`make data` runs the PBMC pipeline in order (fetch, QC and doublets, CellTypist labels, TF list, sequences, folds and metacells) and writes `data/processed/pbmc/` plus summaries in `results/phase1/`. `make figures` regenerates `figures/phase1/`. `make report-figures` writes the final report's five figures (`overview`, `data`, `pilot`, `heldout` and `curves`, each as PDF and PNG) and `numbers.json` to `figures/report/`. `numbers.json` holds every value they plot except the UMAP coordinates in the `data` figure; the `overview` cartoon plots none. It reads the v2 run reports and the score tables of the `final-2026-12-15` snapshot. The `data` figure, drawn last, also needs the processed cells and the fold-1 v2 metacells that `make data` writes. Without them the target still rebuilds the other four figures and their numbers, keeps the `data` figure and its numbers as they were, and ends with an error that names `make data`. Later phases load a fold with `ml4fg.folds.load_fold(k)`.

## XChrom port (steps 2.4 and 2.5)

`python -I scripts/xchrom_parity.py` compares the PyTorch port (`src/ml4fg/xchrom.py`) with the original TensorFlow model on the published `2_cross_samples` weights and writes `results/phase2/xchrom_parity.json` and the test fixture `tests/data/xchrom_tf_logits.npz`. The maximum logit difference is 1.5e-5, under the 1e-4 limit. The second parity check (the port's AUROC on the archive's data within 0.01 of XChrom's reported value) is still open and runs after the midcourse report. `python -I scripts/xchrom_fold1.py` trains XChrom on fold 1 metacells with RNA and TF cell inputs and writes `results/phase2/xchrom_fold1_val.json`. `--kinds tf` trains one input and keeps the saved entries that ran under the same config.
