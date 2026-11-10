# Step 4.1 review, round 1 (c53f483)

| lens | verdict | findings |
|---|---|---|
| design | NOT YET | D1 (minor): the scBasset cut has no reason given at c53f483; the PLAN 4.1 Check still says "scBasset included". D2 (nit): no commit hash in the timing runtime. D3 (nit): checkpoint saves are not in the timing. |
| fairness | GOOD TO GO | P1 (minor): bone marrow is projected at a shared 3e8-pair cap, not under the convergence rule. P2 (minor): the 15 to 30 pass range for XChrom is not argued; XChrom took hundreds of passes at 512 regions. N1 (nit): XChrom timing includes setup. |
| loop | GOOD TO GO | Method sound: warmup excluded, synchronize, pairs/s recomputed, peak follows the Check. Nits: a 150 s window; the PLAN 4.3 tripwire cost is stale; evaluation memory is not measured. |
| data | GOOD TO GO | Real fold 1 splits, evaluation on validation metacells x chr16, padding to 368 keys, inputs match folds.json, the smoke test passes. Nits: folds 2 and 3 reuse fold 1's evaluation time; the XChrom upload falls inside the timed epoch. |
| tests | NOT YET | T1 (minor): no test runs the budget script (a fold-scaling mutant survives). T2 (minor): the max-key peak step is not asserted (a random-units mutant survives). T3 (nit): the evaluation set is not asserted. T4 (nit): `python -I` imports the main tree. |
| record | NOT YET | G1 (major): scBasset is untimed, with no reason, and is missing from the totals. G2 (minor): the tripwire overrun is blamed on throughput when the cause is the price. G3 (minor): the preempted-run numbers cite a log that is not committed. G4 (nit): the PLAN 4.3 tripwire cost is stale. All other figures recompute to the cent. |

# Round 2 (921ffc8)

| lens | verdict | findings |
|---|---|---|
| design | GOOD TO GO | D1 fixed (scBasset cut cited, PLAN 4.1 and 4.3 updated). D2 fixed (provenance recorded, `git_head` and `git_dirty` added). N1 (nit): the git fields will be null on the VM because a `git archive` has no `.git`. |
| record | GOOD TO GO | G1 to G4 fixed (MEASURED). The budget.json figures recompute by hand. G5 (nit): the preempted run used an earlier script version. G6 (nit): PLAN 4.3 still names scBasset in one phrase. |
| tests | NOT YET | T1 fixed (the budget test kills the fold mutant). T4 fixed. T2 still open (minor): the 368 assert also passes for a random batch in 57% of draws, seed 0 included, because of padding to a multiple of 8. Assert the unpadded count of 367, or that the units equal `top`. New nit: both made-up budget totals are over $80, so the over-$80 flag cannot tell the scenarios apart. |

# Round 3 (28dd6ab)

| lens | verdict | findings |
|---|---|---|
| tests | GOOD TO GO | T2 fixed (the random-units mutant is killed by the max 367 / min 316 assert). The budget-flag mutant is killed. Nit: the `VERSION` fallback is untested. |

All six lenses are GOOD TO GO at 28dd6ab.
