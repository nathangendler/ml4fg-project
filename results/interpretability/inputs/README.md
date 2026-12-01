# Frozen interpretation inputs

The manifest records exact downloaded bytes, hashes, source URLs, the focused
TFClass groups, and the control-selection calculation. All paths are relative
to the repository root. No model predictions, ATAC targets, or intervention
effects were used to choose these inputs.

JASPAR profiles come from the [2026 API](https://jaspar2026.elixir.no/api/v1/)
and use the exact human CORE matrix versions already listed in
`results/phase1/tf_list_pbmc.tsv`. The source JSON includes each PFM, species,
experimental assay, and accession. Multiple single-factor profiles are united.
Two downloaded profiles are retained for provenance but excluded from labels:
`MA2629.1` is GSC::TBX21 and `MA0089.3` is MAFG::NRF1. A heterodimer profile
cannot establish the corresponding individual TF's motif without its partner.

TFClass membership is transcribed from the author's
[human classification](http://www.edgar-wingender.de/huTFclassification.html),
explicitly marked draft October 5, 2018. `tfclass_excerpt.html` preserves the
selected family/subfamily/genus rows, while the manifest records the full
3,226,244-byte source's SHA-256. `tfclass_groups.tsv` retains the human UniProt
accessions and the classification identifiers. The four biological groups are
Spi-like, C/EBP, PAX-2-like, and TBrain-related. The latter has no subfamily;
the family is used. Membership is later intersected with model tokens and
fold-specific training eligibility. DDIT3, SPIC, CEBPE, PAX2, and TBR1 remain
visible in group definitions even though they are absent from the PBMC token
list. An ineligible focal TF excludes its entire anchored intervention.

The prospective negative-control candidate order was YY1, NRF1, REST, then
the already rejected CTCF. Candidates must be detected in at least 1% of raw
training cells assigned to metacells in all three folds. The sequence-only
screen requires maximum aligned PFM-probability Pearson correlation below
0.5 against every included profile in the four focal trained-member groups,
considering both strands and all alignments overlapping at least 80% of the
shorter profile. The maxima were YY1 0.526542, NRF1 0.670583, REST 0.465062,
and CTCF 0.570337. REST passed, with training detection 23.1583%, 24.3545%,
and 22.6436% in folds 1–3. All candidate pair scores remain in the manifest.
This is a declared descriptive dissimilarity screen, not a statistical motif
similarity test or evidence of biological independence.

REST is a **singleton negative control**. Its true TFClass genus is
2.3.4.0.27 in broad family 2.3.4; `groups.REST = [REST]` is an explicit
analysis exception and is not asserted to be a complete TFClass family.
The rejected candidates and their profiles remain in the input bundle so
their exclusion can be checked.

The scanner is [MOODS-python 1.9.4.1](https://pypi.org/project/MOODS-python/1.9.4.1/),
pinned with the source archive hash in `env/interpretability-requirements.txt`.
It uses p = 1e-4 per profile per strand, total pseudocount 0.01 per column,
natural log odds, and dynamic-programming precision 2000. The fixed A/C/G/T
background counts all retained model windows, ignores N, and counts overlapping
windows separately. Reverse-complement PFMs are converted to log odds against
the same forward background, then thresholded separately; simply reversing an
already computed PWM would be incorrect for an asymmetric background.
Every hit crossing an N is discarded. Whole hits must fit inside a token's
clipped nominal stem footprint `[-99 + 48k, 145 + 48k) ∩ [0, 1344)`; one hit
may label several overlapping tokens. These footprints describe the stem,
not the wider receptive field created by later DNA self-attention.

The controls, matrix exclusions, and scanner rules were fixed before the
interpretation analysis. Earlier predictive evaluation had already been
viewed, so this is a prospective follow-up analysis, not a claim that the
entire test dataset had never been examined.
