Track M review, test-validity lens (f845be7). VERDICT: NOT YET (three minors).
MEASURED reruns in a copy: 14 fast+memory pass; M.2 loss/floor 1.0029; effect 0.389 -> -0.0011; M.3 losses identical, cross 907 pairs/s (MPS not bitwise reproducible). Mutants caught: bias removed (only by expression test and loss gate), cross-attn zeroed, TF identity ignored, slot identity, mask removed, stem per pair, padding bias 0, null key removed. Bias sign flipped: caught by nothing. Loss gate sound (TF-ignorant 1.205, on/off-only 1.074). Knockout TF-specific (distractor knockout 0.390; half expression 0.200).
| id | sev | finding | fix |
|---|---|---|---|
| T1 | minor | Expression-bias-removed mutant passes effect and knockout checks. | Assert halving planted TF expression roughly halves effect. |
| T2 | minor | Bias sign untested. | Raising a TF's expression raises its attention weight. |
| T3 | minor | Memory test never asserts the optimizer step ran. | Assert scale unchanged or params changed. |
| T4 | nit | Zero-expressed test passes without null key (PyTorch returns 0 for fully masked rows). | Null embedding change changes output. |
| T5 | nit | Tests rewrite tracked results json. | Write only on flag. |
| T6 | nit | N_TF=409, final list 406. | Use 406. |
Side note: knocking out all distractors raises planted effect to 0.635 (softmax normalisation); matters for 7.3 group knockouts.

## Re-review of 2520ff5
T1-T6 fixed (bias-removed mutant fails half-expression gate; sign flip fails new test; null-key removal fails; tests write results only on ML4FG_WRITE_RESULTS=1). Reproduction matches recorded results. Nits: cross_attention does not force eval mode (also efficiency F1); DECISIONS cites an untracked review file.
VERDICT: GOOD TO GO
