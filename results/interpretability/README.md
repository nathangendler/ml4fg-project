# Controlled interpretation evidence

The implementation and validation check are separate from the final biological results. **Final three-fold test interpretation is pending** until the six new replication models finish and their selection is verified.

- [Exact motif/group inputs and negative-control screen](inputs/manifest.json).
- [Current validation-only summary](validation-sanity-v4-2026-11-30/summary.json): four validation metacells × 32 chr16 regions, seven eligible interventions, 32 random controls and 1,000 paired bootstrap replicates.
- [Verification and regeneration evidence](validation-sanity-v4-2026-11-30/verification.json).
- [Frozen scope and source hashes](validation-sanity-v4-2026-11-30/analysis_spec.json).

The current validation version retains identical scan and inference arrays from version 2. Versions 3 and 4 fix deterministic reporting after JSON key sorting and clarify validation-only figure captions; their [reuse receipts](validation-sanity-v4-2026-11-30/inference_reuse.json) preserve the chain. No checkpoint inference was repeated and no scientific settings were changed. The original version-2/3 artifacts, figures and report sources are retained byte for byte in the `history/` ZIP archives, with per-file SHA-256 manifests. Their historical specs bind those archived source versions rather than the current reporting module; extract them into an audit checkout to inspect the original paths. The first specification, superseded before any scanning/inference, is preserved in the local recovery audit.

Small scan/inference receipts are copied verbatim under each analysis's `provenance/` directory. Large numerical arrays remain in ignored `data/processed/interpretability/`, with exact file and array hashes recorded. These validation plots must not be presented as final test results, causal TF effects or physical binding evidence.
