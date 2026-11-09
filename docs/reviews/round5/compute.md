Compute lens, round 5. VERDICT: NOT YET (two majors). Section 5 arithmetic, run counts, cap, scBasset args, resume test, wrapper choice all consistent; 20 assignments add no GPU cost.
| id | severity | step | finding | fix | type |
|---|---|---|---|---|---|
| C23 | major | 4.2, phase 7 | Wrapper restarts VM after any stop; no phase 7 teardown. After queue ends, VM idles billed or is restarted in a loop; a deliberate pause is undone. ~$10 per weekend, ~$34 per week. | Startup script reads run-queue manifest in GCS and halts when empty; wrapper restarts only if no DONE/PAUSE object; add 7.5 teardown (write DONE, disable Scheduler job, verify VM stopped). | plan edit |
| C24 | major | 4.1, 4.3, section 5 | $80 gate runs in 4.1 with default cap; 4.3 sets cap on validation convergence; larger cap scales phase 7 linearly and gate never reruns. | Recompute BUDGET.md after 4.3 with chosen cap; record largest cap under $80 (~4.4e8). | plan edit |
| C25 | minor | 4.1 | Gate is dollars only; $80 buys ~400 serial GPU-h (~17 days) vs planned 8 days. | Add projected serial days and a stop-and-ask threshold in days. | owner decision |
| C26 | minor | 4.2 | Preemption mid-upload can leave a partial checkpoint. | Upload to temp name then copy; keep last two; validate before resume. | plan edit |
| C27 | minor | section 2, 4.2 | Single zone spot T4, no stockout fallback. | Log failed starts; alert owner after N hours to switch to L4 or zone. | plan edit |
| N8 | nit | 2.1 | Bootstrap replicate count and eval host unstated. MEASURED evaltime.py: 143 ms/replicate, 10k replicates ~24 min per comparison per fold, ~2.4 h total on Mac. | Fix count in DECISIONS.md; score on Mac. | plan edit |
| N9 | nit | section 5 | scBasset "up to $5" too high at ~14 epochs (~4e15 FLOPs, <1 h). | Reprice ~$0.30. | plan edit |
