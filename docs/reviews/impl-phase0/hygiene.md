Phase 0 review, hygiene lens. VERDICT: NOT YET.
| id | sev | finding | fix |
|---|---|---|---|
| H1 | major | results/ fully ignored, but every reported number must trace to results/ in a public repo. MEASURED git check-ignore. | Track small text in results/ (json, csv, tsv, configs); ignore heavy subfolders like results/**/preds/; log in DECISIONS. |
| H2 | minor | Global *.npy/*.npz ignores hide arrays in results/ and tests/. | Scope to data/ and checkpoints. |
| H3 | minor | Absolute local paths (/Users/..., /private/tmp/... session paths, Downloads/ML4FG-handoff) committed in docs/review-brief.md, bench/brief-training-time.md, bench/facts.log. | Repo-relative or "not included". |
| H4 | minor | MOODS missing, no deferral logged. | Log deferral. |
| H5 | minor | Narrating comments in ceil.py, simceil.py; dead loop in simceil.py. | Delete. |
| H6 | minor | README names data files without URLs; out.json example writes to repo root. | URLs; write to data/. |
| H7 | minor | No ignores for .env, .venv/, service-account key json. | Add. |
| H8 | minor | Accelerate BLAS pin and MPS assert fail on Linux T4 VM. | Separate VM env file before 4.1. |
| H9 | nit | COMMON.md, REVIEW-RULES.md absent. | Note pending. |
| H10 | nit | round1/2 reviews cite old scratchpad probe paths. | Update. |
Clean: no data or large files, no secrets, no names beyond the user's handle, package builds from fresh clone, bench paths from argv, commit metadata clean.

## Re-review of b640f85
H1-H8 fixed. New H11 minor: dead-loop removal shifted RNG in simceil.py, so round5/eval.md E5-2 numbers no longer reproduce from HEAD (conclusion holds). Fix: note in E5-2 they came from the script at 50a71a8.
VERDICT: NOT YET

## Third look at 2a98803
H11 closed; no new defect.
VERDICT: GOOD TO GO
