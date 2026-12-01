# Plan 003: Test lineage-relevant TF effects with controlled interpretation

## Status

- **Status:** DONE for the frozen three-fold test analysis. All 25 eligible interventions are verified; PAX5 singleton/group in fold 1 are explicitly excluded. Each knockout/attention table contains 342 rows, with 316 estimates and defined 1,000-replicate intervals and 26 structural exclusions. Both real figures passed visual review; eight saved JSON/TSV/README/PNG artifacts regenerate byte for byte. See `results/interpretability/pbmc-controlled-2026-11-30/FINDINGS.md` and `verification.json`. Cumulative conservative cost is $20.217860758, all paid jobs are complete and the owned interpretation volume is deleted.
- **Priority / effort / risk:** P2 / implementation/validation complete; final analysis remains / MED.
- **Category:** direction / scientific interpretation.
- **Budget:** shares the user's **$30 total Modal cap**; use local CPU for scanning/tests/bootstrap/figures, and only the remaining shared $5 inference/interpretation/export reservation for necessary remote inference.
- **Planned at:** `62f7326`, 2026-11-29. **Implementation amendment:** 2026-11-30, appended in `docs/DECISIONS.md`.
- **Depends on:** Plan 001's frozen model loader/selection and the active protocol; final checkpoints from Plan 002. Synthetic tests and the separate validation-only sanity analysis precede final inference. Do not freeze an incomplete final scope while replication is running.
- **Workspace:** `/home/davidx/Downloads/ml4fg-project`; commands run from the root.

## Why this matters

The instructor suggested checking lineage TFs SPI1, CEBPA, PAX5 and TBX21. Attention plots alone do not establish that a model uses a TF's information: removing a key also renormalizes attention on every other key. Produce paired TF/group interventions with matched random controls and a supporting motif-association analysis, including null or contrary findings.

## Current state and constraints

- `src/ml4fg/model.py:127–143` converts `log1p(CP10k)` expression into keys; zero expression removes a TF while retaining a null key:

  ```python
  def build_keys(expr, multiple=8):
      # position 0 is the null key; padding bias is -inf
      M, n_tf = expr.shape
      nz = expr > 0
  ```

- `model.py:151–157` provides `weights_by_tf(w, key_idx, n_tf)`, mapping `(M,H,R,L,K)` weights to `(M,H,R,L,n_tf+1)`; the last column is the null key. `CrossAttnModel.cross_attention` at lines 192–196 returns logits and per-layer weights, asserting eval mode. `train.forward` rebuilds keys from dense expression; `train_xchrom.cell_inputs(..., "tf", ...)` supplies the established expression transform.
- `tests/test_model.py` checks attention extraction against normal inference, absent-key weights, and train-mode rejection. `tests/test_overfit.py` now uses the production `interpretation.core.zero_columns` helper for its planted-TF knockout; the remaining full-effect and half-expression gates are preserved. The final validation record must include this slow gate.
- `results/phase1/untrained_tfs.tsv` lists PAX5 and EBF1 as untrained in fold 1. Do not make a PAX5 or PAX5-anchored group claim in that fold. Normal model inference still retains untrained keys; eligibility only limits interpretation.
- The implemented TFClass map and exact motif sources are hash-bound by `results/interpretability/inputs/manifest.json`. The 2026-11-30 decision amendment fixes trained-member biological groups and the REST singleton-control exception. MOODS p=1e-4, GC matching and fold-specific exclusions are implemented.
- Exact human JASPAR 2026 JSON/PFMs are tracked in `results/interpretability/inputs/jaspar/`, with download rows in `data_manifest.tsv`. The TFClass author-draft excerpt and group table are also tracked. GSC::TBX21 and MAFG::NRF1 heterodimer profiles are preserved as inputs but explicitly excluded from singleton/group motif labels.
- All three processed PBMC folds and the original fold-1 checkpoints are restored locally. `.venv/bin/python` provides the installed scientific package and MOODS-python 1.9.4.1; its source archive is pinned in `env/interpretability-requirements.txt`. The final three-fold selection must come from the Plan 002 finalizer, not a partly trained run.

## Scope and git boundary

Implemented `src/ml4fg/interpretation/{core,motifs,spec,inference,workflow,report}.py` and `scripts/interpretability.py`, with focused interpretation, motif, inference, specification and workflow tests. The nested package isolates analysis additions from the top-level scientific source fingerprints frozen for replication. `tests/test_overfit.py` only shares the production knockout helper; its other checks remain. Exact input rows, pinned scanner requirements and the dated decision amendment accompany the implementation.

Tracked specs/tables live under `results/interpretability/<analysis-id>/`, shared exact inputs under `results/interpretability/inputs/`, and two figures under `figures/interpretability/<analysis-id>/`; bulky scan/attention/intervention arrays stay in ignored `data/processed/interpretability/<analysis-id>/`. `README.md` documents the workflow, and `make interpret-figures` regenerates figures from completed tables without inference or bootstrap. Reuse Plan 001's loader and hashes. No architecture, training, split, checkpoint, or primary-endpoint changes; no bone-marrow analysis or cherry-picked test examples. If creating a branch use `codex/`; keep the logical commit separate, e.g. `Interpretability: add controlled TF interventions and motif analysis`.

## Steps

### 1. Freeze a bounded analysis specification and verified inputs

Freeze `results/interpretability/<analysis-id>/analysis_spec.json` against the existing exact-input manifest before examining test-derived effects. Record schema, protocol/selection hashes, source revision, run IDs, TF ordering/data hashes, scanner version, matrix IDs/hashes, TFClass source/version, exact membership, eligibility, grid, aggregation, matching rules, random seeds and uncertainty settings. The four biological focal TFs are SPI1/CEBPA/PAX5/TBX21. REST is the selected singleton negative control, chosen solely using matrices and training-member expression. The prospective alternate order YY1, NRF1, REST, CTCF and all candidate scores are recorded; REST passes the fixed maximum aligned-PFM Pearson <0.5 screen, while the others fail. Its one-member analysis entry is explicitly not its broad TFClass family.

The final analysis ID is `pbmc-controlled-2026-11-30`, using `main_reg` seed 0 in all three folds from `results/final/experiments/pbmc-replication/snapshots/replication-2026-11-30/model_selection.json` after the finalizer completes. Retain per-fold/per-seed rows and the selection snapshot in the spec. Analyze all test-split metacells and exactly 256 chr8/chr9 regions selected by ascending SHA-256 of peak ID, then retained in original source order. This bounded subset is declared before effects, and no test outcome determines inclusion. Map expected lineages to the actual PBMC labels before analysis. Distinguish expected-lineage association in a fold where that lineage trained from generalization to a held-out lineage. PAX5's B-held-out interpretation is unavailable, even if it can be interpreted in other folds.

Freeze exact monomer/dimer handling, both-strand scanning, pseudocounts, and a sequence-only background: A/C/G/T composition of retained model windows, ignoring N, with overlaps counted per window and that convention disclosed. Use p=1e-4. Group motif labels use the union of the actual included trained members' matrices, not a convenient representative. If a dimer-only matrix lacks a defensible TF attribution, record that ambiguity and skip the affected claim rather than substituting a monomer.

Implemented CLI (the final `prepare` command requires the completed Plan 002 selection):

```bash
.venv/bin/python -I scripts/interpretability.py prepare --selection results/final/experiments/pbmc-replication/snapshots/replication-2026-11-30/model_selection.json --analysis-id pbmc-controlled-2026-11-30 --n-regions 256
.venv/bin/python -I scripts/interpretability.py validate --spec results/interpretability/pbmc-controlled-2026-11-30/analysis_spec.json
.venv/bin/python -I scripts/interpretability.py scan --spec results/interpretability/pbmc-controlled-2026-11-30/analysis_spec.json
.venv/bin/python -I scripts/interpretability.py run --spec results/interpretability/pbmc-controlled-2026-11-30/analysis_spec.json --device cpu
.venv/bin/python -I scripts/interpretability.py report --spec results/interpretability/pbmc-controlled-2026-11-30/analysis_spec.json
```

`validate` is read-only and checks all identities/inputs without predictions or outcome-based selection. Scan runs on sequence inputs only. The separate `validation-sanity-v4-2026-11-30` specification uses the old `pbmc-final/evaluation-2026-11-29` fold-1 checkpoint, 32 chr16 regions and up to four validation metacells (`prepare --grid val --n-regions 32 --unit-limit 4`). It exercises declared interventions without overwriting the final spec or contributing final test results. Existing predictive evaluation and paired-comparison artifacts are not rerun or altered.

**Verify:** `.venv/bin/python -m pytest -q tests/test_interpret_spec.py tests/test_interpret.py`; expected: wrong TF order/selection hash fails; untrained focal TF/fold is skipped before inference; missing matrices/groups fail rather than fabricating values. `validate` exits nonzero listing unresolved inputs, or 0 with the frozen spec hash.

### 2. Implement interventions with comparable random controls

The reusable intervention helper clones expression, zeros specified columns, and reuses `train.forward`/`build_keys`. Never modify original inputs, weights, BatchNorm buffers, null key, or unrelated TFs. Singleton `{t}` and biological group interventions use the frozen map intersected with dataset tokens and fold-trained TFs. REST receives only its singleton control intervention, never a family knockout. Record absent/untrained members. An untrained focal TF makes its singleton and anchored group unavailable; dropping only other group members must not become a PAX5-labelled result.

For each metacell and intervention, count targeted **expressed** keys actually removed. Use 32 fixed-seed random controls removing exactly that many trained, expressed TFs outside the target group. Zero removed keys is a no-op; insufficient candidates is an explicit unavailable control. Record random TF IDs and removed expression mass so cardinality matching is not mistaken for complete mechanistic equivalence. All paired calculations use identical model, unit, region and seed identities.

Export signed probability drop `sigmoid(base_logits) - sigmoid(knockout_logits)`. Also compute, per metacell, mean drop on motif-bearing regions minus mean drop on GC-matched motif-free regions; subtract the mean corresponding random-control contrast. Publish raw, motif, random and adjusted components. Match region GC in fixed 0.05-wide bins, using seed 0 and no replacement; record unmatched positives and exclude them from both terms of the matched contrast. Never choose negative regions by their observed effect. Groups use the trained-member motif union. Freeze other matching details in the spec.

Aggregate equally over metacells within each cell type. Keep per-seed values, and label cross-seed summaries descriptive. For uncertainty use 1,000 paired resamples (seed 0) of whole metacells within a cell type and whole region IDs with replacement, retaining all baseline/intervention/control values for each sampled occurrence. Redo the frozen matching rule on sampled occurrences, one-to-one without replacement at occurrence level, and score matched pairs only; do not count tokens or seeds as independent biological replicates. Report unavailable intervals where resampling cannot define the statistic.

**Verify:** `.venv/bin/python -m pytest -q tests/test_interpret.py tests/test_interpret_inference.py`; expected: no mutation, no-op and all-zero inputs, exact expressed-key control counts, trained eligibility, finite predictions and chunked equivalence. Include a deterministic example where unrelated-key removal changes predictions, proving the matched-null correction differs from raw change.

### 3. Scan motifs with verified coordinates and summarize attention

Derive the nominal **stem** receptive fields from actual conv/pool operations, not the 48-bp token stride alone. For the current stem (`model.py:21–23,45–48`), token k has nominal half-open interval `[-99 + 48*k, 145 + 48*k)`, clipped to `[0,1344)`. The first and last clipped intervals are `[0,145)` and `[1197,1344)`. Validate this with independent discrete input-index propagation through the actual layers. A motif labels a token only if its entire hit interval is inside the clipped field. Preserve overlapping token labels and both-strand coordinates.

Stream small inference batches, call `eval()`/inference mode, extract explicit weights, and map them by TF identity with `weights_by_tf`. Own-key scores use the focal column; group scores sum trained-member columns before uniform averaging over layers and heads. Average metacell attention equally within each cell type before its token AUROC. Do not select the best head/layer after seeing motifs.

Choose motif-negative tokens without attention scores: same 0.05 GC bin and clipped receptive-field length/edge class, seed 0, one negative per positive without replacement. Record unmatched positives and exclude them from AUROC; report unavailable all-positive/all-negative cases. For each of 1,000 bootstrap replicates (seed 0), resample metacells within cell type and recompute their mean attention, then resample whole region IDs with replacement, retaining all tokens of each sampled occurrence. Redo the fixed GC/length matching at occurrence level and compute AUROC from matched pairs only. This preserves within-region token dependence without pretending that original cross-region matching pairs form independent blocks. Do not report a token-level independent-observation CI. Compare expected lineages with the other pre-specified cell types.

DNA self-attention precedes cross-attention, so these are positional associations with stem footprints, not literal receptive fields of the final representations or evidence of direct TF binding. Keep that limitation in the result caption.

**Verify:** `.venv/bin/python -m pytest -q tests/test_interpret_motifs.py tests/test_interpret.py tests/test_model.py`; expected: independently derived fields, boundary/strand/overlap/N-base handling, empty labels and matching shortages pass, and explicit-attention logits retain existing parity with normal inference.

### 4. Share the planted-motif gate and run the declared analysis

Use the production intervention helper for the zero-expression knockout in `tests/test_overfit.py`; retain the existing loss-floor, full-effect and half-expression assertions. This validates wiring, not a requirement that real data show the expected biology.

**Verify:** `.venv/bin/python -m pytest -q tests/test_overfit.py` passes, including the existing requirement that the planted effect after knockout is below 10% of its unperturbed effect. Run this slow gate once after the helper change, not repeatedly while editing prose.

After the validation sanity check and final spec freeze, run `validate`, `scan`, `run`, then `report` on the final selected checkpoints. Use the shared Modal ledger and remaining inference reserve, including CPU/RAM/transfer costs; the old GCP interpretation cost was unmeasured. If full inference does not fit, freeze a smaller sequence/ID-selected scope before inspecting effects and document that amendment. Do not spend training or contingency reserves silently. Repeated execution must refuse conflicting existing results and preserve spec/model hashes.

The paid alternative to local `run` is `scripts/interpret_dispatch.py --spec <final-spec> --modal /home/davidx/.local/bin/modal`, executed with `.venv/bin/python -I`. It checks that replication finalization is complete and the three-fold selection matches, requires today's verified `results/interpretability/pricing-YYYY-MM-DD.json`, and reserves one T4 + two CPU + 8 GiB worker with a 3,600-second timeout and no retry. The current maximum reservation is $0.8756908 inside the existing $5 inference allocation, including startup/shutdown and $0.10 overhead. It verifies identities, controls, array digests, no-ops and FP32 attention parity before closing the ledger reservation and deleting only its task-owned volume. A failure retains evidence and reservation for explicit reconciliation. This adapter has synthetic tests; no paid interpretation run has occurred yet.

### 5. Export explicit coverage and two useful figures

Produce `eligibility.tsv`, `knockout.tsv`, `attention.tsv`, and `summary.json`. Include experiment/run/fold/seed/grid/cell-type/TF/intervention identity; trained/untrained/missing group members; relevant unit/region/positive/negative/control counts; matching losses; raw/adjusted effects or AUROC and CIs; statuses and reasons; input/output hashes and runtime. Skipped cases have null values, not zeros. The summary lists all requested cases, including failures and untrained exclusions.

Render controlled knockout effects by cell type/TF and attention-to-motif AUROC with coverage gaps visible. Regenerate from saved tables via `report --from-tables` / `make interpret-figures PY='.venv/bin/python -I'`; do not rerun training or pick attractive examples while plotting. Inspect the figures for labels, intervals, and missing-case handling.

**Verify:** run the focused interpretation tests, including workflow/report fixtures, for table counts/status rules/provenance and regeneration. The final validation outcome is recorded in the verification receipt; no full-repository-suite pass is claimed; final test-analysis coverage and verification are now recorded separately. `git diff --exit-code -- results/phase1 results/phase2 results/phase3 results/phase4 results/trackM` exits 0; leave `ML4FG_WRITE_RESULTS` unset when testing.

## Done criteria

- [x] Exact motif/family inputs, scanner dependency, control-selection evidence and prospective scope are implemented and hash-verified.
- [x] Nested interpretation modules, isolated CLI, table-based figure command and focused tests are implemented.
- [x] Recorded the validation-sanity run, 91 focused checks and both slow planted-motif gates in `results/interpretability/validation-sanity-v4-2026-11-30/verification.json`; eight saved artifacts regenerate byte for byte.
- [x] After Plan 002 completed, froze and validated the final three-fold specification against the exact new selection; `freeze-verification.json` records its SHA-256 and the pre-effect checks.
- [x] The shared planted-motif knockout gate and real-analysis synthetic tests pass (91 focused checks plus two planted cases).
- [x] Every required eligible focal-TF/fold/seed has a result; structural exclusions such as PAX5/fold1 are explicit. Missing matrices/checkpoints, unavailable controls and execution failures keep affected eligible cases incomplete unless the scope is prospectively amended; a table of failures alone is not completion.
- [x] Controlled knockout and attention tables/figures regenerate from recorded inputs and retain null/negative findings.
- [x] Captions distinguish model intervention from biological causality and attention association from direct binding.
- [x] Mark the plan DONE only after real analysis and visual review; code/spec complete alone is an intermediate milestone.

## STOP conditions and maintenance

Run `git diff --stat 62f7326..HEAD -- src/ml4fg/model.py src/ml4fg/train.py src/ml4fg/tfs.py src/ml4fg/folds.py tests/test_overfit.py tests/test_model.py data_manifest.tsv docs/DECISIONS.md` first. Reconcile drift, especially stem geometry. Stop the affected analysis on unverifiable matrices, ambiguous coordinates/group definitions, model/data/TF-order mismatch, or changed frozen analysis choices. Continue synthetic tests if data recovery is blocked. Do not lower the evidentiary standard to obtain a positive figure. Later architectural changes require new geometry/parity checks; different TF mappings or model selections require a new analysis spec/version.
