# Legacy files of the preprint

These files belong to the bioRxiv preprint (Ruthbah et al., 2026) and are kept for reference only. They are **not** part of the protocol.

- `oral_gut_microbiome_fusion.ipynb`: the original in-sample analysis of the Ferretti cohort. It contains the helper `build_site_table`, applies the variance filter and the CLR transformation to all subjects before cross-validation, and computes SHAP values from a model fitted on all subjects.
- `results_preprint/`, `results_replication_preprint/`: figures and tables produced by that notebook.

Use `microbiome_fusion_replication.ipynb` and `microbiome_site_attribution.py` (version 0.2.0) in the main folder, which implement the leakage-free workflow described in the protocol.
