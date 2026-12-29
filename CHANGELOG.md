# Changelog

## Unreleased

### Changed
- Split the Streamlit dashboard into `src/medprogress/ui.py` and `src/medprogress/ui_results.py`.
- Extended the missing-modality stress test to Random Forest, Logistic Regression, and the neural model.
- Redesigned the neural fusion model with larger residual encoders, class weights, a cosine scheduler, and early stopping.
- Added an external-validation CLI for prepared longitudinal CSVs.
- Relaxed `torch` version pin from `==2.7.1+cpu` to `>=2.3.0,<3`.
- Relaxed `streamlit` pin from `==1.66.1` to `>=1.30,<2`.
- `benchmark_modalities` now reports persistence and majority baselines for both Random Forest and Logistic Regression.
- `subgroup_metrics` now distinguishes missing age in the test set from missing age in the training set.
- `MultimodalFusionNet.forward` derives feature-group slices from the column lists instead of hard-coded indices.
- `run_experiment` can skip feature-model training for stage-only ("simple numbers") cohorts.
- The Streamlit dashboard no longer displays feature-group benchmark rows or the neural-model score for simple-number cohorts.

### Added
- Early stopping, a learning-rate scheduler, class weights, and a slightly larger encoder for the neural fusion model.
- Tests for missing-modality stress testing, subgroup age handling, and simple-number experiment skipping.

### Fixed
- The simple-number route no longer presents meaningless 0% accuracy rows.
- Baseline rows are now present for Logistic Regression results.