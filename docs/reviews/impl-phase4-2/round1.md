# Step 4.2 review, round 1 (19502ab)

| lens | verdict | findings |
|---|---|---|
| fairness | GOOD TO GO | The four models share patience, cadence, backstop, selection, region sets and resume, all MEASURED. F1 (minor): XChrom is built without `torch.manual_seed`, so its initial weights are not reproducible. N1 (nit): there is no `stopped_by` field in the report. |
| record | GOOD TO GO | DECISIONS, PLAN and the commit message match the code. 13 step 4.2 tests passed on CPU. H1 (nit): the scBasset cut does not say who decided it. H2 (nit): stale scBasset and tripwire-cost phrases in PLAN 4.3. H3 (nit): a missing `gsutil` raises instead of printing. H4 (nit): XChrom is not seeded before `tx.build` (same as fairness F1). |
| data | GOOD TO GO | Splits, labels, sequences, TF inputs, XChrom inputs, the tripwire baseline (0.235529) and resume without double-counting are all MEASURED. D1 (nit): the tripwire assert runs after training. D2 (nit): no data-identity hash in config. D3 (nit): XChrom selection uses unclipped BCE. |
| loop | NOT YET | L1 (minor): `gsutil_copy` deletes the dropped GCS files even when the `cp` failed, so two failed copies empty the bucket (MEASURED with a fake gsutil). L2 (nit): no timeout on gsutil. L3 (nit): resume reads local files only. Resume, atomic saves, the 15-minute timer, restarts and save cost are sound. |
| design | NOT YET | fold1_runs.py matches PLAN 4.3 and DECISIONS for all four models, and the checkpoint content matches PLAN 4.2 (INFERRED from code). D1 (minor): nothing enforces the $10 cap; at the 50-pass backstop the four runs total $13.68 (MEASURED arithmetic). D2 (nit): the tripwire assert runs after training. |
| tests | NOT YET | The 4.2 Check kills the scaler-not-restored, non-atomic-save and XChrom-sampler mutants (MEASURED). T1 (minor): the timer test cannot detect a timer that is never reset (mutant survives). T2 (minor): no test runs fold1_runs.py. T3 (nit): delete-before-write order is not tested. T4 (nit): global RNG restore is not tested and has no effect today. |

# Round 2 (3339613)

| lens | verdict | findings |
|---|---|---|
| design | GOOD TO GO | D1 fixed: `--max-hours` limit, kept across resume, `stopped_by: budget`. D2 fixed: the tripwire assert runs before the model is built. N1 (nit): hold back a margin for loading, replay, scoring and boot when setting `--max-hours`. |
| loop | GOOD TO GO | L1 to L3 fixed (MEASURED by mutants m2 to m4, all caught). Budget stop and resume are sound. L4 (nit): the save on a budget stop is untested, because the scripted clock makes the 15-minute save fire every step (mutant m1 survives). |
| tests | GOOD TO GO | T1 to T3 fixed. Mutants for timer-not-reset, delete-before-write, GCS remove after a failed copy, and hours not restored are all killed (MEASURED). The fold1_runs.py end-to-end test passes on a clean copy (MEASURED, 8:08). N1 (nit): the end-to-end test does not check that hours carry across a resume; the unit test does. T4 stays a nit. |
