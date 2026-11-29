# Plan 003: Test lineage-relevant TF effects with controlled interpretation

## Status

- **Status:** TODO; existing synthetic checks are not real-data interpretation results.
- **Priority / effort / risk:** P2 / L (roughly 2–3 engineering/analysis days, with motif acquisition and compute still unmeasured) / MED.
- **Category:** direction / scientific interpretation.
- **Budget:** shares the user's **$30 total Modal cap**; use local CPU for scanning/tests/bootstrap/figures, and only the remaining shared $5 inference/interpretation/export reservation for necessary remote inference.
- **Planned at:** `62f7326`, 2026-11-29.
- **Depends on:** Plan 004's protocol and Plan 001's frozen model loader/selection; final checkpoints from Plan 002. Synthetic tests and a validation-only sanity analysis can precede final inference.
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
- `tests/test_model.py:178–199` checks attention extraction against normal inference, absent-key weights, and train-mode rejection. `tests/test_overfit.py:55–58,88–97,127–130` performs a planted-TF knockout with a separate scaling helper. The real intervention helper must also be used by that synthetic knockout gate.
- `results/phase1/untrained_tfs.tsv` lists PAX5 and EBF1 as untrained in fold 1. Do not make a PAX5 or PAX5-anchored group claim in that fold. Normal model inference still retains untrained keys; eligibility only limits interpretation.
- `docs/DECISIONS.md` fixes TFClass subfamilies (or a family with no subfamilies), trained-member group knockouts, and same-size random knockout controls. `docs/PLAN.md:115` specifies MOODS p=1e-4, GC-matched negative tokens, and fold-specific exclusions. The map and real analysis code are absent.
- `src/ml4fg/tfs.py:13–21` only consumes JASPAR names and matrix IDs. The manifest lists the JASPAR metadata JSON, but the payload is not local and no PFM/PWM artifact is tracked. Inspect the restored payload for matrices; retrieve exact versioned matrices if it contains only metadata. Do not invent matrices from IDs or logos.
- No processed data/checkpoints are local. Bare `python` is unavailable; system Python lacks `anndata`, MOODS and the installed package. Restore a compatible Python >=3.12 project environment first; add only an explicitly pinned scanner dependency required for this work.

## Scope and git boundary

Create `src/ml4fg/interpret.py`, `scripts/interpretability.py`, `tests/test_interpret.py`; separate scanner/coordinate logic into `src/ml4fg/motifs.py` and `tests/test_motifs.py` if needed. Change only the knockout invocation in `tests/test_overfit.py`, preserving its other checks. Add exact interpretation input rows to `data_manifest.tsv`, a small `env/interpretability-requirements.txt`, and an appended interpretation-specification record in `docs/DECISIONS.md`.

Write tracked specs/maps/tables under `results/interpretability/` and two figures under `figures/interpretability/`; bulky hits and attention arrays stay in ignored `data/processed/interpretability/`. Add regeneration usage to `README.md` and a narrowly scoped `interpret-figures` Makefile target. Reuse Plan 001's loader and hashes. No architecture, training, split, checkpoint, or primary-endpoint changes; no bone-marrow analysis or cherry-picked test examples. If creating a branch use `codex/`; keep the logical commit separate, e.g. `Interpretability: add controlled TF interventions and motif analysis`.

## Steps

### 1. Freeze a bounded analysis specification and verified inputs

Create `results/interpretability/analysis_spec.json` plus `tf_motif_map.tsv` before examining test-derived effects. Record schema, protocol/selection hashes, source revision, run IDs, TF ordering/data hashes, scanner version, matrix IDs/hashes, TFClass source/version, exact membership, eligibility, grid, aggregation, matching rules, random seeds and uncertainty settings. Freeze SPI1/CEBPA/PAX5/TBX21 and one negative-control TF whose motifs are dissimilar to all four. CTCF is a candidate, not an assumed validated control; choose using matrices and training-expression eligibility, never the smallest observed effect.

Use the budget-selected `main_reg` family from `results/final/experiments/{experiment_id}/snapshots/{snapshot}/model_selection.json`, retaining per-fold/per-seed rows and the snapshot ID in the analysis spec. Analyze all declared test-split metacells and chr8/chr9 regions, or a deterministic sequence/identity-selected subset fixed here before outcomes; any reduction must be explicit. Map expected lineages to the actual PBMC labels before analysis. Distinguish expected-lineage association in a fold where that lineage trained from generalization to a held-out lineage. PAX5's B-held-out interpretation is unavailable, even if it can be interpreted in other folds.

Freeze exact monomer/dimer handling, both-strand scanning, pseudocounts, and a sequence-only background: A/C/G/T composition of retained model windows, ignoring N, with overlaps counted per window and that convention disclosed. Use p=1e-4. Group motif labels use the union of the actual included trained members' matrices, not a convenient representative. If a dimer-only matrix lacks a defensible TF attribution, record that ambiguity and skip the affected claim rather than substituting a monomer.

New CLI contracts (not existing commands):

```bash
python -I scripts/interpretability.py validate --spec results/interpretability/analysis_spec.json
python -I scripts/interpretability.py scan --spec results/interpretability/analysis_spec.json
python -I scripts/interpretability.py run --spec results/interpretability/analysis_spec.json
python -I scripts/interpretability.py report --spec results/interpretability/analysis_spec.json
```

`validate` is read-only and checks all identities/inputs without predictions or outcome-based selection. Scan runs on sequence inputs only. A separate validation-sanity specification/output may use SPI1 plus the control first; it must never overwrite the final spec or contribute final test results.

**Verify:** `python -m pytest -q tests/test_interpret.py -k 'spec or eligibility'`; expected: wrong TF order/selection hash fails; untrained focal TF/fold is skipped before inference; missing matrices/groups fail rather than fabricating values. `validate` exits nonzero listing unresolved inputs, or 0 with the frozen spec hash.

### 2. Implement interventions with comparable random controls

The reusable intervention helper clones expression, zeros specified columns, and reuses `train.forward`/`build_keys`. Never modify original inputs, weights, BatchNorm buffers, null key, or unrelated TFs. Singleton `{t}` and group interventions use the frozen map intersected with dataset tokens and fold-trained TFs. Record absent/untrained members. An untrained focal TF makes its singleton and anchored group unavailable; dropping only other group members must not become a PAX5-labelled result.

For each metacell and intervention, count targeted **expressed** keys actually removed. Use 32 fixed-seed random controls removing exactly that many trained, expressed TFs outside the target group. Zero removed keys is a no-op; insufficient candidates is an explicit unavailable control. Record random TF IDs and removed expression mass so cardinality matching is not mistaken for complete mechanistic equivalence. All paired calculations use identical model, unit, region and seed identities.

Export signed probability drop `sigmoid(base_logits) - sigmoid(knockout_logits)`. Also compute, per metacell, mean drop on motif-bearing regions minus mean drop on GC-matched motif-free regions; subtract the mean corresponding random-control contrast. Publish raw, motif, random and adjusted components. Match region GC in fixed 0.05-wide bins, using seed 0 and no replacement; record unmatched positives and exclude them from both terms of the matched contrast. Never choose negative regions by their observed effect. Groups use the trained-member motif union. Freeze other matching details in the spec.

Aggregate equally over metacells within each cell type. Keep per-seed values, and label cross-seed summaries descriptive. For uncertainty use 1,000 paired resamples (seed 0) of whole metacells within a cell type and whole region IDs with replacement, retaining all baseline/intervention/control values for each sampled occurrence. Redo the frozen matching rule on sampled occurrences, one-to-one without replacement at occurrence level, and score matched pairs only; do not count tokens or seeds as independent biological replicates. Report unavailable intervals where resampling cannot define the statistic.

**Verify:** `python -m pytest -q tests/test_interpret.py -k knockout`; expected: no mutation, no-op and all-zero inputs, exact expressed-key control counts, trained eligibility, finite predictions and chunked equivalence. Include a deterministic example where unrelated-key removal changes predictions, proving the matched-null correction differs from raw change.

### 3. Scan motifs with verified coordinates and summarize attention

Derive the nominal **stem** receptive fields from actual conv/pool operations, not the 48-bp token stride alone. For the current stem (`model.py:21–23,45–48`), token k has nominal half-open interval `[-99 + 48*k, 145 + 48*k)`, clipped to `[0,1344)`. The first and last clipped intervals are `[0,145)` and `[1197,1344)`. Validate this with independent discrete input-index propagation through the actual layers. A motif labels a token only if its entire hit interval is inside the clipped field. Preserve overlapping token labels and both-strand coordinates.

Stream small inference batches, call `eval()`/inference mode, extract explicit weights, and map them by TF identity with `weights_by_tf`. Own-key scores use the focal column; group scores sum trained-member columns before uniform averaging over layers and heads. Average metacell attention equally within each cell type before its token AUROC. Do not select the best head/layer after seeing motifs.

Choose motif-negative tokens without attention scores: same 0.05 GC bin and clipped receptive-field length/edge class, seed 0, one negative per positive without replacement. Record unmatched positives and exclude them from AUROC; report unavailable all-positive/all-negative cases. For each of 1,000 bootstrap replicates (seed 0), resample metacells within cell type and recompute their mean attention, then resample whole region IDs with replacement, retaining all tokens of each sampled occurrence. Redo the fixed GC/length matching at occurrence level and compute AUROC from matched pairs only. This preserves within-region token dependence without pretending that original cross-region matching pairs form independent blocks. Do not report a token-level independent-observation CI. Compare expected lineages with the other pre-specified cell types.

DNA self-attention precedes cross-attention, so these are positional associations with stem footprints, not literal receptive fields of the final representations or evidence of direct TF binding. Keep that limitation in the result caption.

**Verify:** `python -m pytest -q tests/test_motifs.py tests/test_interpret.py tests/test_model.py`; expected: independently derived fields, boundary/strand/overlap/N-base handling, empty labels and matching shortages pass, and explicit-attention logits retain existing parity with normal inference. If scanner logic remains in `interpret.py`, put the motif cases there and omit the nonexistent test path.

### 4. Share the planted-motif gate and run the declared analysis

Use the production intervention helper for the zero-expression knockout in `tests/test_overfit.py`; retain the existing loss-floor, full-effect and half-expression assertions. This validates wiring, not a requirement that real data show the expected biology.

**Verify:** `python -m pytest -q tests/test_overfit.py` passes, including the existing requirement that the planted effect after knockout is below 10% of its unperturbed effect. Run this slow gate once after the helper change, not repeatedly while editing prose.

After the validation sanity check and final spec freeze, run `validate`, `scan`, `run`, then `report` on the final selected checkpoints. Use the shared Modal ledger and remaining inference reserve, including CPU/RAM/transfer costs; the old GCP interpretation cost was unmeasured. If full inference does not fit, freeze a smaller sequence/ID-selected scope before inspecting effects and document that amendment. Do not spend training or contingency reserves silently. Repeated execution must refuse conflicting existing results and preserve spec/model hashes.

### 5. Export explicit coverage and two useful figures

Produce `eligibility.tsv`, `knockout.tsv`, `attention.tsv`, and `summary.json`. Include experiment/run/fold/seed/grid/cell-type/TF/intervention identity; trained/untrained/missing group members; relevant unit/region/positive/negative/control counts; matching losses; raw/adjusted effects or AUROC and CIs; statuses and reasons; input/output hashes and runtime. Skipped cases have null values, not zeros. The summary lists all requested cases, including failures and untrained exclusions.

Render controlled knockout effects by cell type/TF and attention-to-motif AUROC with coverage gaps visible. Regenerate from saved tables via `report`/`make interpret-figures`; do not rerun training or pick attractive examples while plotting. Inspect the figures for labels, intervals, and missing-case handling.

**Verify:** `python -m pytest -q tests/test_interpret.py` checks table counts/status rules/provenance and regeneration on a small fixture; `python -m pytest -q -m 'not slow' tests/` passes in the restored environment. `git diff --exit-code -- results/phase1 results/phase2 results/phase3 results/phase4 results/trackM` exits 0; leave `ML4FG_WRITE_RESULTS` unset when testing.

## Done criteria

- [ ] Exact motif/family inputs, control selection and analysis settings are frozen and hash-verified.
- [ ] The shared planted-motif knockout gate and real-analysis synthetic tests pass.
- [ ] Every required eligible focal-TF/fold/seed has a result; structural exclusions such as PAX5/fold1 are explicit. Missing matrices/checkpoints, unavailable controls and execution failures keep affected eligible cases incomplete unless the scope is prospectively amended; a table of failures alone is not completion.
- [ ] Controlled knockout and attention tables/figures regenerate from recorded inputs and retain null/negative findings.
- [ ] Captions distinguish model intervention from biological causality and attention association from direct binding.
- [ ] Mark the plan DONE only after real analysis and visual review; code/spec complete alone is an intermediate milestone.

## STOP conditions and maintenance

Run `git diff --stat 62f7326..HEAD -- src/ml4fg/model.py src/ml4fg/train.py src/ml4fg/tfs.py src/ml4fg/folds.py tests/test_overfit.py tests/test_model.py data_manifest.tsv docs/DECISIONS.md` first. Reconcile drift, especially stem geometry. Stop the affected analysis on unverifiable matrices, ambiguous coordinates/group definitions, model/data/TF-order mismatch, or changed frozen analysis choices. Continue synthetic tests if data recovery is blocked. Do not lower the evidentiary standard to obtain a positive figure. Later architectural changes require new geometry/parity checks; different TF mappings or model selections require a new analysis spec/version.
