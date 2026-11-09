Eval lens, round 5. VERDICT: NOT YET (four minors). Round-4 edits verified: 15-cell fallback fully removed, contrast means cell-weighted both sides, ceiling wording matches section 3. MEASURED test metacell sizes 17-51 (median 29, 35 metacells), sizes.py.
| id | severity | step | finding | fix |
|---|---|---|---|---|
| E5-1 | minor | 2.1 | Paired bootstrap vs cross-fit unspecified: copies' halves, reselection per replicate, region resampling across differing selected sets. Wrong implementation puts copies in both halves. | Per replicate resample metacells within stratum; copies keep original half in every assignment; redo selection+scoring per assignment; one region weight vector over all test regions; test no barcode in both halves. |
| E5-2 | minor | 2.1, section 3 | Mean of per-region sqrt(max(0,SB)) biased low; median unbiased. MEASURED simceil.py: true mean 0.656-0.666 vs ceiling mean 0.634-0.642; medians match. | Compare to ceiling on medians; label mean ceiling slight underestimate; no "at ceiling" from means. |
| E5-3 | minor | 7.1, 5 | Extra fold-1 metacell-seed run's role in endpoint unstated; seed cuts not required equal across compared models. | Exclude it from endpoint; seed cuts apply equally to main, adaLN, XChrom+TF. |
| E5-4 | minor | 2, 0.3 | Section 2 says every metacell equal weight, contradicting 2.1 contrast means; section 2 endpoint omits cross-fit, and 0.3 copies section 2 as pre-registration. | "except the two contrast means (2.1)"; 0.3 records full 2.1 endpoint. |
| E5-5 | nit | 2.1 | Singleton seen types fall in one half (E4-6). | Accept with one clause. |
| E5-6 | nit | section 3 | Probe paths should be bench/review-probes/. | Fix paths. |
| E5-7 | nit | 2.1 | Own-fraction AUROC oracle includes own label, optimistic. | Note it or leave-one-out. |
