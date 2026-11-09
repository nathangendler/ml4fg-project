Phase 0 review, data-facts lens. VERDICT: NOT YET. Two reruns byte-identical to bench/facts.json; data/raw SHA-256 match original downloads; pbmc size matches 10x; lambert identical to live v1.01; both log lines accurate.
| id | sev | finding | fix |
|---|---|---|---|
| F1 | major | Motif file is JASPAR 2026 (live "latest"), plan says 2024. With 2024: 323 TFs (not 409), keys per cell median 54, per metacell 241. Lineage TFs present in both. | Owner decision: record 2026, or switch to 2024 and update section 3. |
| F2 | minor | No manifest of URLs and SHA-256; JASPAR latest moves. | Manifest now. |
| F3 | minor | Exact match also needs multi-threaded Accelerate; VECLIB_MAXIMUM_THREADS=1 gives 16 clusters, 381 metacells. | State conditions in log line. |
| F4 | minor | No lock file. | conda list --explicit. |
| F5 | nit | data_facts.py does not assert JASPAR next is null. | Assert. |
| F6 | nit | Stale scratchpad paths in facts.log, review-brief.md. | Drop. |

## Re-review of b640f85
All earlier findings fixed (manifest URLs re-downloaded and SHA match; lock-only env reproduces facts.json). New N1 minor: JASPAR URL release=2024 is ignored and serves moving latest; pinned host jaspar2026.elixir.no gives 892 matrices, 206,460 bytes, sha256 e0b97c08bf75dcc29b0aa855526328cb1e183f136492981f2a756348b327acde, and data_facts output identical. Fix: point manifest at pinned host, replace local file, fix log wording.
VERDICT: NOT YET

## Third look at 2a98803
N1 closed (fresh download matches manifest and local file; rerun identical).
VERDICT: GOOD TO GO
