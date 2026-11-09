# Phase 3 review round 3: runtime loop (dde8aca)

N1 is fixed: the learning rate no longer depends on the ceiling. No new blocker or major.

- **Warmup.** 1,000 steps up to 1e-3. One evaluation pass is 21,448 steps, so the tripwire evaluations run at peak lr. MEASURED (read). The tripwire timing is INFERRED.
- **Where the lr is set.** After the clip and before the scaler step, on every group. MEASURED.
- **Halving.** At 3, 6 and 9 evaluations without a new best, with a floor of 1e-5, and a reset on a new best. Stop at 10. MEASURED; the test passes.
- **Ceiling.** The lr path is the same with a ceiling of 4 or 400 steps. MEASURED.
- **Resume.** Scale and plateau are saved and restored. The resume test compares logits at 1e-4. MEASURED.
- **state_dict.** Returns a deep copy, and the snapshot test passes. MEASURED.
- **Leftovers.** No leftover `warmup_cosine` or scheduler references. MEASURED.
- **Records.** The 3.2 numbers are pinned to 5602e6b, the XChrom BN gap is recorded, and `owner_decision` is in the JSON. MEASURED.
- **Tests.** 23 passed, 2 deselected, on CPU. MEASURED.

## Nits
- The DECISIONS loop line still says "scheduler".
- `lr` and `warmup_steps` are not in state_dict, so a resume must pass the same values.

VERDICT: GOOD TO GO
