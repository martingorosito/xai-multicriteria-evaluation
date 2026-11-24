"""Generate a synthetic (toy) dataset to run the code without the original study data.

The study data cannot be shared. This script creates an artificial dataset with the same
*structure* as the analysis file (number and type of variables, four outcome classes), but with
generic variable names, generic codes and randomly chosen associations:

- 43 features: 7 numerical (NumVar_*), 11 binary (BinVar_*), 24 ordinal (OrdVar_*) and
  1 categorical (CatVar_1);
- outcome `Target` with four classes, 0-3, labelled C1-C4. C1 is the reference class, C2 and C3
  depend on two independent latent factors, and C4 combines both. The notebooks compare C2, C3
  and C4 with C1 in three binary datasets;
- each feature is a noisy function of the two latent factors, with random loadings, so the models
  have some signal to learn;
- about 2% of the values of each feature are missing (completely at random).

Nothing in these data reflects the original variables, their coding or the study population, and
results obtained with them will not match the paper.

Usage (from the repository root):
    python src/generate_toy_data.py                  # 5000 rows -> data/toy_data.csv
    python src/generate_toy_data.py --n 20000 --seed 1
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

N_NUMERICAL, N_BINARY, N_ORDINAL, N_CATEGORICAL = 7, 11, 24, 1
CLASS_PROBS = np.array([0.33, 0.27, 0.13, 0.27])   # C1, C2, C3, C4
MISSING_RATE = 0.02                                # share of missing values per feature


def _make_spec(rng):
    """Random specification of every feature: type, loadings and distribution parameters."""
    spec = {}
    for i in range(1, N_NUMERICAL + 1):
        spec[f'NumVar_{i}'] = dict(kind='num', scale=rng.uniform(1, 20), loc=rng.uniform(0, 50),
                                   integer=bool(rng.random() < 0.5))
    for i in range(1, N_BINARY + 1):
        spec[f'BinVar_{i}'] = dict(kind='bin', prevalence=rng.uniform(0.05, 0.4))
    for i in range(1, N_ORDINAL + 1):
        n_levels = int(rng.integers(3, 6))
        spec[f'OrdVar_{i}'] = dict(kind='ord', probs=rng.dirichlet(np.full(n_levels, 3.0)))
    for i in range(1, N_CATEGORICAL + 1):
        spec[f'CatVar_{i}'] = dict(kind='bin', prevalence=rng.uniform(0.3, 0.7))
    for s in spec.values():
        # loadings on the two latent factors; about a third of the features carry little signal
        strength = 0.05 if rng.random() < 0.33 else 0.45
        s['loadings'] = rng.uniform(-strength, strength, size=2)
    return spec


def generate(n=5000, seed=0, missing_rate=MISSING_RATE):
    rng = np.random.default_rng(seed)
    spec = _make_spec(rng)

    target = rng.choice(4, size=n, p=CLASS_PROBS / CLASS_PROBS.sum())
    factor_a = np.isin(target, [1, 3]).astype(float) + rng.standard_normal(n)   # drives C2 and C4
    factor_b = np.isin(target, [2, 3]).astype(float) + rng.standard_normal(n)   # drives C3 and C4
    latent = np.column_stack([factor_a, factor_b])
    latent = (latent - latent.mean(axis=0)) / latent.std(axis=0)

    data = {}
    for name, s in spec.items():
        a, b = s['loadings']
        score = latent @ s['loadings'] + np.sqrt(1 - a**2 - b**2) * rng.standard_normal(n)
        if s['kind'] == 'num':
            values = s['loc'] + s['scale'] * score
            values = values.round(0) if s['integer'] else values.round(2)
        elif s['kind'] == 'ord':
            cut_points = np.quantile(score, np.cumsum(s['probs'])[:-1])
            values = np.searchsorted(cut_points, score)
        else:
            values = (score > np.quantile(score, 1 - s['prevalence'])).astype(int)
        data[name] = values.astype(float)

    df = pd.DataFrame(data)
    for col in df.columns:
        if not col.startswith('CatVar'):
            df.loc[rng.random(n) < missing_rate, col] = np.nan
    df['Target'] = target
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--n', type=int, default=5000, help='number of rows (default 5000)')
    parser.add_argument('--seed', type=int, default=0, help='random seed (default 0)')
    parser.add_argument('--out', default=str(ROOT / 'data' / 'toy_data.csv'), help='output file')
    args = parser.parse_args()

    df = generate(args.n, args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, sep=';', index=False)
    print(f'Wrote {len(df)} rows x {df.shape[1]} columns to {out}')
    print(df['Target'].map(lambda c: f'C{c + 1}').value_counts().sort_index())


if __name__ == '__main__':
    main()
