# Multi-criteria evaluation of explainable AI in health research

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25020327.svg)](https://doi.org/10.5281/zenodo.25020327) [![tests](https://github.com/martingorosito/xai-multicriteria-evaluation/actions/workflows/tests.yml/badge.svg)](https://github.com/martingorosito/xai-multicriteria-evaluation/actions/workflows/tests.yml)

Code accompanying the paper:

> Gorosito, M. A., Yazidi, A., Berg, B., Øiestad, B. E., Sivertsen, B., Richardsen, K. R., Grotle, M.,
> & Haugerud, H. Multi-Criteria Evaluation of Explainable AI in Health Research: Application to Pain
> and Psychological Distress in Young Adults. *BMC Medical Informatics and Decision Making*
> (accepted for publication).

## About the paper

Explanation quality is hard to assess because there are no standard evaluation practices. The paper
applies a functionally grounded, multi-criteria framework to compare intrinsically interpretable
models and post-hoc explainers on data from the Norwegian Students' Health and Well-being Survey
(SHoT2018). Three binary classification datasets compare chronic pain, psychological distress and
their co-occurrence with a healthy group.

Four explanation methods are compared through their global feature importance:

- **Logistic Regression (LR)**: absolute coefficients;
- **SHAP** and **LIME**, explaining a CatBoost classifier: mean absolute local attributions;
- **Tsetlin Machine (TM)**: frequency of variables (variable importance) and of binary features
  (literal importance) in the learned clauses.

Explanation quality is measured with four properties of the Co-12 framework:

| Property | Method | Measure |
|---|---|---|
| Correctness | Single deletion | Mean of Pearson's and Spearman's correlation between feature importance and the drop in AUC when the feature is removed |
| Continuity | Stability for slight variations | Cosine distance between the importances of models trained on original and perturbed data, divided by the mean Gower distance (lower is better); also local for SHAP and LIME |
| Consistency | Implementation invariance | Cosine similarity between the importances of runs that differ only in the random seed and those of the best run; also local for SHAP and LIME |
| Coherence | Agreement between methods | Sum of Kendall's τ between the importance rankings of each pair of methods |

Each experiment is repeated over 30 runs with an 80/20 train/test split. **The results of the
study are reported in the paper.** This repository contains the analysis code only.

## Toy data and differences from the paper

The SHoT2018 data cannot be shared. So that the code can be run, `src/generate_toy_data.py` creates
a synthetic dataset with the same structure as the analysis file (43 numerical, ordinal, binary and
categorical features and four outcome classes), but:

- variables have generic names (`NumVar_1`, `BinVar_1`, `OrdVar_1`, …) and generic codes;
- the classes are labelled C1–C4. C1 is the reference (healthy) group, and the three binary datasets
  compare C2, C3 and C4 with C1;
- the associations between features and classes are random.

**Results and figures in `results/` and `figures/` are produced from the toy data and do not match
those in the paper.** Please refer to the paper for the actual results.

Other notes:

- The model settings used in every evaluation are in `settings/models.yml`; the grids searched in
  notebook 2 are in `settings/grid_settings.yml`. The hyperparameters reported in the paper are in
  its supplementary material.
- The perturbed datasets for Continuity (notebook 4) keep the predicted class of a reference
  CatBoost classifier.
- In Correctness, LIME's global importance is computed on a random sample of 500 test samples per run
  (SHAP uses the whole test set).
- Notebook 8 builds the summary tables and radar charts from the results of notebooks 3 and 5–7,
  following the description in the paper.

## Repository structure

```
├── data/                   toy data and perturbed datasets (generated, not tracked by git)
├── figures/                figures produced by the notebooks
├── notebooks/
│   ├── 01_datasets.ipynb             binary datasets, class distribution, variables by class
│   ├── 02_grid_search.ipynb          hyperparameter search (CatBoost, Tsetlin Machine)
│   ├── 03_correctness.ipynb          single deletion; discrimination of the models
│   ├── 04_perturbed_datasets.ipynb   perturbed samples within a Gower distance ε
│   ├── 05_continuity.ipynb           global and local Lipschitz estimates
│   ├── 06_consistency.ipynb          similarity across random seeds
│   ├── 07_coherence.ipynb            Kendall's τ between methods
│   └── 08_summary.ipynb              summary tables and radar charts
├── results/                tables produced by the notebooks
├── settings/
│   ├── dtypes.yml          variable types
│   ├── grid_settings.yml   hyperparameter grids
│   └── models.yml          model settings used in the evaluation
├── src/
│   ├── generate_toy_data.py  synthetic dataset
│   └── helpers.py            preprocessing, models, explanations, TM importances, perturbation, plots
├── requirements.txt
└── LICENSE
```

## How to run

Requires Python 3.8 or later.

```bash
python -m venv .venv
.venv\Scripts\activate             # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
python src/generate_toy_data.py    # writes data/toy_data.csv
jupyter notebook notebooks/
```

Run the notebooks in order; notebook 4 must run before notebook 5, and notebook 8 needs the results
of notebooks 3 and 5–7. Notebook 2 is optional. With the full settings (30 runs, three datasets,
three noise levels) notebooks 3 and 5–7 take many hours on a laptop CPU: Correctness retrains the
Tsetlin Machine once for every binary feature, and LIME and the SHAP permutation explainer are slow.
Lower `N_RUNS` and the number of explained samples at the top of each notebook for a quick run.

## License

MIT (see `LICENSE`).

## Citation

If you use this code, please cite the paper above (accepted for publication; the reference will be
updated on publication).


The code itself is archived on Zenodo: [10.5281/zenodo.25020327](https://doi.org/10.5281/zenodo.25020327) (all versions).