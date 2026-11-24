"""Helper functions: data preparation, models, explanations, Tsetlin Machine importances,
perturbed samples and Gower distance, summary statistics and plots."""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import statsmodels.api as sm
from catboost import CatBoostClassifier
from lime.lime_tabular import LimeTabularExplainer
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (enables IterativeImputer)
from sklearn.impute import IterativeImputer
from sklearn.metrics import roc_curve
from sklearn.pipeline import FunctionTransformer, Pipeline
from sklearn.preprocessing import KBinsDiscretizer, MinMaxScaler, OneHotEncoder
from statsmodels.discrete.discrete_model import Logit
from tmu.models.classification.vanilla_classifier import TMClassifier

CLASS_NAMES = ['C1', 'C2', 'C3', 'C4']
# Each outcome class is compared with the reference class C1 in a separate binary dataset.
OUTCOMES = {'C2': 1, 'C3': 2, 'C4': 3}
# Explanation methods compared. The Tsetlin Machine has two feature importances (literal and variable).
METHODS = ['LR', 'SHAP', 'LIME', 'TM-Literal', 'TM-Variable']
METHOD_COLOURS = dict(zip(METHODS, ['#BF616A', '#D08770', '#EBCB8B', '#A3BE8C', '#B48EAD']))
FEATURE_TYPES = ['Numerical', 'Ordinal', 'Boolean', 'Categorical']


# ----------------------------------------------------------------------------- Data

def get_binary_dataset(df, outcome, target='Target'):
    """Rows of the reference class C1 and of `outcome`, with a 0/1 target (1 = outcome)."""
    data = df[df[target].isin([0, OUTCOMES[outcome]])].copy()
    data[target] = (data[target] == OUTCOMES[outcome]).astype(int)
    return data.reset_index(drop=True)


def feature_groups(x, dtypes):
    """Feature names by type, and `x` with its columns ordered numerical, ordinal, boolean, categorical."""
    groups = {g: list(dtypes.get(g) or []) for g in FEATURE_TYPES}
    order = sum((groups[g] for g in FEATURE_TYPES), [])
    return x[order], groups


def source_variable(feature, variables):
    """Original variable of an encoded feature: 'OrdVar_1_2' -> 'OrdVar_1' (not 'OrdVar_10')."""
    feature = feature.lstrip('¬')
    for var in variables:
        if feature == var or feature.startswith(f'{var}_'):
            return var
    return None


def _to_int(X):
    return pd.DataFrame(np.rint(X)).astype(int)


class Preprocessor:
    """Imputation and encoding, fitted on a training set and applied to any other set.

    - Missing values: iterative imputation, bounded by the observed range of each variable.
    - `transform_bb`: for Logistic Regression and CatBoost. Numerical and ordinal features scaled to
      [0, 1], binary features unchanged, categorical features one-hot encoded.
    - `transform_tm`: for the Tsetlin Machine (0/1 only). Numerical features binned into quartiles
      and one-hot encoded, ordinal and categorical features one-hot encoded, binary features unchanged.
    """

    def __init__(self, groups):
        self.groups = groups

    def fit(self, x):
        num, ordi, boo, cat = (self.groups[g] for g in FEATURE_TYPES)
        self.variables = list(x.columns)
        self.imputer = IterativeImputer(min_value=x.min().values, max_value=x.max().values, random_state=0).fit(x)
        xi = self._impute(x)

        self.bb = ColumnTransformer([
            ('Number', MinMaxScaler(), num),
            ('Ordinal', Pipeline([('to_int', FunctionTransformer(_to_int)), ('scale', MinMaxScaler())]), ordi),
            ('Boolean', FunctionTransformer(_to_int), boo),
            ('Category', Pipeline([('to_int', FunctionTransformer(_to_int)),
                                   ('one-hot', OneHotEncoder(handle_unknown='ignore', drop='if_binary',
                                                             sparse_output=False))]), cat),
        ], sparse_threshold=0).fit(xi)
        self.bb_names = num + ordi + boo + list(self.bb.named_transformers_['Category']['one-hot'].get_feature_names_out(cat))

        self.tm = ColumnTransformer([
            ('Number', KBinsDiscretizer(n_bins=4, encode='onehot-dense', strategy='quantile'), num),
            ('Category', Pipeline([('to_int', FunctionTransformer(_to_int)),
                                   ('one-hot', OneHotEncoder(handle_unknown='ignore', drop='if_binary',
                                                             sparse_output=False))]), cat + ordi),
            ('Boolean', FunctionTransformer(_to_int), boo),
        ], sparse_threshold=0).fit(xi)
        kbd = self.tm.named_transformers_['Number']
        bin_names = [f'{var}_[{edges[j]:.2f}, {edges[j + 1]:.2f}]'
                     for var, edges, n in zip(num, kbd.bin_edges_, kbd.n_bins_) for j in range(n)]
        self.tm_names = bin_names + list(self.tm.named_transformers_['Category']['one-hot'].get_feature_names_out(cat + ordi)) + boo
        return self

    def _impute(self, x):
        return pd.DataFrame(self.imputer.transform(x[self.variables]), columns=self.variables)

    def transform_bb(self, x):
        return pd.DataFrame(self.bb.transform(self._impute(x)), columns=self.bb_names)

    def transform_tm(self, x):
        return pd.DataFrame(self.tm.transform(self._impute(x)), columns=self.tm_names).astype(np.uint32)

    def columns_of(self, variable, names):
        """Encoded columns (in `names`) that belong to `variable`."""
        return [c for c in names if source_variable(c, self.variables) == variable]


def to_variables(importance, variables):
    """Sum an importance indexed by encoded feature over the features of each original variable."""
    groups = importance.groupby(lambda f: source_variable(f, variables)).sum()
    return groups.reindex(variables).fillna(0.0)


# ----------------------------------------------------------------------------- Models

def fit_lr(x, y):
    """Logistic Regression (statsmodels Logit with an intercept)."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return Logit(np.asarray(y), sm.add_constant(x, has_constant='add')).fit(disp=0, maxiter=200)


def lr_proba(result, x):
    return np.asarray(result.predict(sm.add_constant(x, has_constant='add')))


def lr_importance(result):
    """Global feature importance of Logistic Regression: absolute value of the coefficients."""
    return result.params.drop('const').abs()


def fit_catboost(x, y, params, seed=0):
    model = CatBoostClassifier(**params, random_seed=seed, allow_writing_files=False)
    return model.fit(x, np.asarray(y))


def fit_tm(x, y, params, epochs):
    """Tsetlin Machine trained for a fixed number of epochs."""
    model = TMClassifier(**params)
    X, Y = x.to_numpy(dtype=np.uint32), np.asarray(y, dtype=np.uint32)
    for _ in range(epochs):
        model.fit(X, Y)
    return model


def tm_predict_proba(model, X):
    """Probability of the positive class for a tmu TMClassifier: softmax over the scaled class sums."""
    X = np.asarray(X, dtype=np.uint32)
    if not np.array_equal(model.X_test, X):
        model.encoded_X_test = model.clause_banks[0].prepare_X(X)
        model.X_test = X.copy()
    proba = np.zeros(X.shape[0])
    for e in range(X.shape[0]):
        class_sums = np.array([
            np.dot(model.weight_banks[i].get_weights(),
                   model.clause_banks[i].calculate_clause_outputs_predict(model.encoded_X_test, e)).astype(np.int32)
            for i in range(model.number_of_classes)], dtype=float)
        class_sums = class_sums * 4 / model.number_of_clauses
        p = np.exp(class_sums) / np.sum(np.exp(class_sums))
        proba[e] = p[1]
    return proba


def get_threshold(y_true, y_proba):
    """Probability threshold that maximises the geometric mean of sensitivity and specificity."""
    fpr, tpr, thresholds = roc_curve(y_true, y_proba)
    return thresholds[np.argmax(np.sqrt(tpr * (1 - fpr)))]


# ----------------------------------------------------------------------------- Explanations

def shap_tree_values(model, x):
    """Local SHAP values of a tree model (TreeExplainer), one row per sample."""
    values = shap.TreeExplainer(model)(x).values
    return pd.DataFrame(values, columns=x.columns)


def shap_permutation_values(model, x, background):
    """Local SHAP values of the positive-class probability (permutation explainer, model-agnostic)."""
    explainer = shap.Explainer(lambda X: model.predict_proba(X)[:, 1], background)
    return pd.DataFrame(explainer(x).values, columns=x.columns)


def lime_explainer(x_train, n_numerical, seed=0):
    """LIME tabular explainer. Only numerical features are treated as continuous."""
    return LimeTabularExplainer(x_train.to_numpy(), feature_names=list(x_train.columns),
                                class_names=['C1', 'Outcome'],
                                categorical_features=list(range(n_numerical, x_train.shape[1])),
                                discretize_continuous=False, random_state=seed)


def lime_values(explainer, model, x, num_samples=5000):
    """Local LIME weights for the positive class, one row per sample."""
    rows = []
    for i in range(len(x)):
        exp = explainer.explain_instance(x.iloc[i].to_numpy(), model.predict_proba,
                                         num_features=x.shape[1], num_samples=num_samples)
        weights = dict(exp.as_map()[1])
        rows.append([weights.get(j, 0.0) for j in range(x.shape[1])])
    return pd.DataFrame(rows, columns=x.columns)


def global_importance(local_values):
    """Global importance of an additive explainer: mean absolute local attribution of each feature."""
    return local_values.abs().mean(axis=0)


def tm_importances(model, feat_names, variables):
    """Feature importance of a Tsetlin Machine from the literals included in its clauses.

    - literal importance: number of times each binary feature appears in a clause, as a positive or
      negated literal (one value per binary feature);
    - variable importance: number of clauses that include at least one literal of each original
      variable, counting a variable once per clause however many of its literals the clause uses.
    """
    n = len(feat_names)
    owner = [source_variable(f, variables) for f in feat_names]
    literal = np.zeros(n)
    variable = pd.Series(0.0, index=variables)
    for c in range(model.number_of_classes):
        for p in range(2):
            for i in range(model.number_of_clauses // 2):
                included = [k % n for k in range(2 * n) if model.get_ta_action(i, k, c, p) == 1]
                np.add.at(literal, included, 1)
                for var in {owner[k] for k in included}:
                    variable[var] += 1
    return pd.Series(literal, index=feat_names), variable


# ----------------------------------------------------------------------------- Similarities

def cosine_similarity(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return 0.0 if na == 0 or nb == 0 else float(np.dot(a, b) / (na * nb))


def rowwise_cosine_distance(A, B):
    """1 - cosine similarity between corresponding rows of two arrays."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    norms = np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1)
    sim = np.divide(np.sum(A * B, axis=1), norms, out=np.zeros(len(A)), where=norms > 0)
    return 1 - sim


# ----------------------------------------------------------------------------- Perturbed samples (Continuity)

def data_info(x, groups):
    """Type, mean, mode, observed categories and range of each variable (from the training set)."""
    info = {}
    for g in FEATURE_TYPES:
        for var in groups[g]:
            col = x[var].dropna()
            info[var] = {'type': g, 'mean': col.mean(), 'mode': col.mode()[0],
                         'categories': np.sort(col.unique()), 'min': col.min(), 'max': col.max(),
                         'range': col.max() - col.min()}
    return info


def fill_missing(x, info):
    """Replace missing values with the mean (numerical) or the most frequent value (other types)."""
    x = x.copy()
    for var in x.columns:
        x[var] = x[var].fillna(info[var]['mean'] if info[var]['type'] == 'Numerical' else info[var]['mode'])
    return x


def gower_similarity(A, B, types, ranges):
    """Gower similarity between corresponding rows of A and B: 1 - |a - b| / range for numerical and
    ordinal variables, 1 if equal (else 0) for binary and categorical variables, averaged over variables."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    scaled = np.isin(types, ['Numerical', 'Ordinal'])
    safe_range = np.where(ranges > 0, ranges, 1.0)
    sim = np.where(scaled, 1 - np.abs(A - B) / safe_range, (A == B).astype(float))
    return sim.mean(axis=1)


def perturb_dataset(x, predict, info, epsilon, rng, max_steps=5, max_passes=5):
    """Perturbed copy of `x` in which every sample keeps the model's predicted class and lies within
    a Gower distance `epsilon` of the original sample.

    For each sample the variables are visited in random order. Each variable is perturbed
    repeatedly (numerical: + N(0, 1); ordinal and categorical: another observed category; binary:
    flipped once) and each step is kept only while the predicted class is unchanged and the Gower
    distance stays within `epsilon`, for at most `max_steps` steps. Samples left unchanged after a
    pass over all variables get another pass, up to `max_passes`.

    `predict` maps a DataFrame with the columns of `x` to predicted classes (0/1). Missing values
    are filled first (see `fill_missing`). Returns the perturbed data and the Gower distance of each
    sample to its original.
    """
    cols = list(x.columns)
    X0 = fill_missing(x, info)[cols].to_numpy(float)
    n, p = X0.shape
    types = np.array([info[c]['type'] for c in cols])
    ranges = np.array([info[c]['range'] for c in cols], float)
    lo = np.array([info[c]['min'] for c in cols], float)
    hi = np.array([info[c]['max'] for c in cols], float)
    cats = [info[c]['categories'].astype(float) for c in cols]

    def classes(A):
        return np.asarray(predict(pd.DataFrame(A, columns=cols)))

    pred0 = classes(X0)
    S = X0.copy()
    for _ in range(max_passes):
        rows = np.where(gower_similarity(S, X0, types, ranges) >= 1 - 1e-12)[0]   # still unchanged
        if len(rows) == 0:
            break
        order = np.argsort(rng.random((len(rows), p)), axis=1)
        for j in range(p):
            feat = order[:, j]
            cur = S[rows].copy()
            alive = np.ones(len(rows), dtype=bool)
            for _step in range(max_steps):
                idx = np.where(alive)[0]
                if len(idx) == 0:
                    break
                prop = cur[idx].copy()
                f = feat[idx]
                for k in np.unique(f):
                    r = np.where(f == k)[0]
                    if types[k] == 'Numerical':
                        prop[r, k] += rng.standard_normal(len(r))
                    elif types[k] == 'Boolean':
                        prop[r, k] = 1 - prop[r, k]
                    else:   # another category than the original value
                        choices = cats[k]
                        og = X0[rows[idx[r]], k]
                        pos = np.searchsorted(choices, og)
                        in_choices = (pos < len(choices)) & (choices[np.minimum(pos, len(choices) - 1)] == og)
                        high = len(choices) - in_choices.astype(int)
                        draw = np.floor(rng.random(len(r)) * high).astype(int)
                        draw = np.where(in_choices & (draw >= pos), draw + 1, draw)
                        prop[r, k] = choices[np.minimum(draw, len(choices) - 1)]
                    prop[r, k] = np.clip(prop[r, k], lo[k], hi[k])
                same_class = classes(prop) == pred0[rows[idx]]
                distance = 1 - gower_similarity(prop, X0[rows[idx]], types, ranges)
                ok = same_class & (distance <= epsilon)
                cur[idx[ok]] = prop[ok]
                alive[idx] = ok & (types[f] != 'Boolean')
            S[rows] = cur

    distances = 1 - gower_similarity(S, X0, types, ranges)
    return pd.DataFrame(S, columns=cols, index=x.index), distances


# ----------------------------------------------------------------------------- Summary statistics

def mean_ci(values, level=0.95):
    """Mean with a t-based confidence interval."""
    v = np.asarray(pd.Series(values).dropna(), float)
    if len(v) < 2:
        return pd.Series({'mean': v.mean() if len(v) else np.nan, 'ci_low': np.nan, 'ci_high': np.nan})
    half = stats.t.ppf((1 + level) / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return pd.Series({'mean': v.mean(), 'ci_low': v.mean() - half, 'ci_high': v.mean() + half})


def format_ci(row, digits=3):
    return f"{row['mean']:.{digits}f} ({row['ci_low']:.{digits}f} - {row['ci_high']:.{digits}f})"


# ----------------------------------------------------------------------------- Plots

def plot_grouped_boxplots(data, value, group='Outcome', by='Method', order=None, groups=None,
                          ylabel='', title='', log=False):
    """One group of boxes per outcome (binary dataset), one box per method, from a long DataFrame."""
    order = order or [m for m in METHODS if m in set(data[by])] or list(dict.fromkeys(data[by]))
    groups = groups or list(dict.fromkeys(data[group]))
    palette = plt.get_cmap('tab10').colors
    colours = {m: METHOD_COLOURS.get(m, palette[i % len(palette)]) for i, m in enumerate(order)}
    width = 0.8 / len(order)
    fig, ax = plt.subplots(figsize=(4 + 2.5 * len(groups), 5))
    for gi, g in enumerate(groups):
        for mi, m in enumerate(order):
            vals = data.loc[(data[group] == g) & (data[by] == m), value].dropna()
            if vals.empty:
                continue
            bp = ax.boxplot(vals, positions=[gi + (mi - (len(order) - 1) / 2) * width], widths=width * 0.9,
                            patch_artist=True, showfliers=True)
            bp['boxes'][0].set_facecolor(colours[m])
            bp['medians'][0].set_color('black')
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if log:
        ax.set_yscale('log')
    handles = [plt.Rectangle((0, 0), 1, 1, color=colours[m]) for m in order]
    ax.legend(handles, order, loc='center left', bbox_to_anchor=(1, 0.5), frameon=False)
    fig.tight_layout()
    return fig


def plot_radar(values, title='', ylim=(0, 1)):
    """Radar chart: one polygon per method (rows of `values`) over the metrics (columns)."""
    metrics = list(values.columns)
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw={'polar': True})
    for method, row in values.iterrows():
        vals = row.tolist() + row.tolist()[:1]
        colour = METHOD_COLOURS.get(method, '#88C0D0')
        ax.plot(angles, vals, color=colour, linewidth=2, label=method)
        ax.fill(angles, vals, color=colour, alpha=0.1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics)
    ax.tick_params(axis='x', pad=18)
    ax.set_rlabel_position(22.5)
    ax.set_ylim(*ylim)
    ax.set_title(title, pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.1), frameon=False)
    fig.tight_layout()
    return fig


def save_figure(fig, path, formats=('png', 'svg'), dpi=300):
    """Save a figure in the given formats."""
    for fmt in formats:
        fig.savefig(f'{path}.{fmt}', format=fmt, dpi=dpi, bbox_inches='tight')
