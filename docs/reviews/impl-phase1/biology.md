Phase 1 review, biology lens. VERDICT: NOT YET (three minors).
| id | sev | finding | fix |
|---|---|---|---|
| G1 | minor | Majority voting labels NK-like cells as T; they train in the ILC fold. 86 cells NK by per-cell CellTypist but labelled outside ILC, 69 in training metacells (18% of the 392 held out); mc165 "Treg" is 6/8 NK with FOXP3 0. | Exclude from fold-k (all splits) any cell whose per-cell low prediction is a held-out-class type (B 16, Mono 31, ILC 69); record counts. |
| G2 | minor | Plasma cells train in no split, section 2 says they train in the B fold. | Fix section 2, log. |
| G3 | minor | 3 TFs lost from 409 not named; one is FOXP3 (0.98% retained). | Name FOXP3, ZKSCAN3, ZNF726; flag FOXP3 absent. |
| G4 | nit | Lambert/JASPAR symbol aliases (TBXT, ZFTA, SCAND3); no PBMC effect. | Alias map before 5.2. |
| G5 | nit | HSC/MPP coarse label "Megakaryocyte precursor". | Relabel in figures. |
| G6 | nit | Untrained lists mix lineage TFs with threshold noise. | Report separately. |
MEASURED clean: Scrublet's 114 cytotoxic-T calls look like true doublets (2x RNA, 1.9x ATAC counts; T+NK, CD8+CD4, T+myeloid signatures; NK cluster loses 0.9%); auto threshold 0.23 vs fixed 0.25; cluster rule removes exactly clusters 9, 10, 12; held-out classes clean by fine type; markers pass; TF rule correct; untrained lists biologically sensible.

## Re-review of 4150063, d0f9014
G1-G3 fixed. 29 excluded DC2 are monocyte-like (CellTypist calls 28 classical monocytes; monocyte markers at classical levels; not doublets), so exclusion is correct; DC2 keeps 116 training cells in fold 2. Hierarchy remap leaves held-out classes unchanged (755 / 3,257 / 392). mc165 gone; BNC2 newly untrained in ILC fold (NK program was leaking). Nits: Cycling NK/mono/B and Mono-mac not mapped to held-out classes (<=5 cells); untrained lists mix lineage TFs with threshold noise.
VERDICT: GOOD TO GO
