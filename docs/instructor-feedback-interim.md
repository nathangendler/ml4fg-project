# Instructor feedback on the interim report (verbatim)

Interim report: 13/17

Good. The modeling and controls are solid, but the report needs more context and data exploration. I recommend reporting results on the held-out B-cell metacells, since that is the question the project asks. RNA nearest neighbours beats every model even on training chromosomes, which suggests the TF conditioning is underfitting rather than the sequence part, so you could try having the model predict only the deviation from each region's mean so it focuses on cell-type-specific signal. As you note, the 1% peak and TF filters used all cells, so for the final results define them on training cells only. With only 260 training metacells, smaller metacells may also help the model learn the TF-to-accessibility mapping. Please add an EDA figure (e.g. a UMAP by cell type and a histogram of fraction open), a sentence or two on the biological motivation, and replace file paths and run names with plain descriptions.
