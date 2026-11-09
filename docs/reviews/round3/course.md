Course fit round 3. Round-2 fixes in and correct except: headline has no decision rule and no adaLN comparison; 5.2 dependency new defect.

| id | sev | step | finding | evidence | fix | type |
|---|---|---|---|---|---|---|
| R9 | major | 7.1, 5, 7 | Headline-unit decision cannot be made: no step trains or prices a single-cell model. | MEASURED: 4.3 metacell only; section 5 metacell only; Proposal 2 single-cell conditional on budget. | (a) Fix metacells; single-cell results via member-cell labels; single-cell training a stretch goal; delete 7.1 and section 7. Or (b) one priced single-cell main-model run on fold 1 before 7.1. | owner decision (a simpler) |
| R10 | minor | 2, 7.2 | Primary endpoint has no win rule across 3 folds x 3 seeds and no adaLN comparison. | MEASURED: goal; instructor feedback. | Record a win rule (e.g. paired-bootstrap CI excludes 0 in >=2 of 3 folds, seed-averaged); pre-register main vs adaLN as second endpoint or narrow goal. | plan edit + owner decision |
| R11 | minor | 4.3, 1.4, 5.2 | 5.2 still prerequisite of 4.3 though PBMC list no longer depends on bone marrow. | MEASURED | Finalize PBMC list in 1.4; 4.3 depends on 1.4; 5.2 bone marrow only. | plan edit |
| R12 | minor | 7.2, 7.3 | Cheap baselines on folds 2-3 unstated; endpoint not defined for bone marrow lineages. | MEASURED | Mean and NN baselines on every fold; apply endpoint definition to 5.3 lineages. | plan edit |
| R13 | nit | header | Stale "round 1". | | Round 2. | |
| R14 | nit | phase 7 | No relative size. | | Add. | |
| R15 | nit | 0.x | Numbering starts 0.2. | | Renumber. | |
| R16 | nit | section 2 | TF-tokens row ~200 words. | | Split into three rows. | |

Plan coherent; nothing fails to earn its place except R9(a) simplification.

VERDICT: NOT YET
