# Data

The study data (SHoT2018) cannot be shared and are not included in this repository.

Create the synthetic dataset used by the notebooks from the repository root:

```bash
python src/generate_toy_data.py
```

This writes `data/toy_data.csv`: semicolon-separated, one row per (artificial) participant, with
43 features with generic names (see `settings/dtypes.yml`) and the outcome `Target` (0–3, classes
C1–C4). The notebooks build three binary datasets from it: C2, C3 and C4, each against the reference
class C1.

Notebook 4 writes the perturbed datasets used for Continuity to `data/noise/` (one file per binary
dataset and noise level).

The toy data are random and say nothing about the study population.
