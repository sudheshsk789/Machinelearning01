"""Duplicate-safe diabetes classification and audit workflow."""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, confusion_matrix,
                             f1_score, fbeta_score, make_scorer,
                             matthews_corrcoef, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedGroupKFold,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data" / "MLNN_assignment_data_2026A.xlsx"
FIGURES = ROOT / "figures"
SEED = 19
FEATURES = ["pregnancies", "glucose", "blood_pressure", "skin_thickness",
            "insulin", "bmi", "diabetes_pedigree", "age"]
ZERO_COLUMNS = ["glucose", "blood_pressure", "skin_thickness", "insulin", "bmi"]
TARGET_MAP = dict.fromkeys(("1", "positive", "pos", "yes", "true"), 1)
TARGET_MAP.update(dict.fromkeys(("0", "negative", "neg", "no", "false"), 0)
)
MISSING = {"", "?", "n/a", "missing", "null", "none", "-999"}
PAIRED = sns.color_palette("Paired", 12)
PAIRED_DIVERGING = LinearSegmentedColormap.from_list(
    "paired_diverging", [PAIRED[0], "white", PAIRED[5]]
)
SCORER = make_scorer(matthews_corrcoef)


class ClinicalMasker(BaseEstimator, TransformerMixin):
    """Mask biological zeros and impossible ages during pipeline fitting."""

    def fit(self, x, y=None):
        self.n_features_in_ = x.shape[1]
        return self

    def transform(self, x):
        values = np.asarray(x, dtype=float).copy()
        for column in ZERO_COLUMNS:
            index = FEATURES.index(column)
            values[:, index] = np.where(values[:, index] == 0, np.nan,
                                         values[:, index])
        age_index = FEATURES.index("age")
        ages = values[:, age_index]
        values[:, age_index] = np.where((ages < 18) | (ages > 100),
                                        np.nan, ages)
        return values


def parse(value, column):
    """Recover messy numeric encodings and map target text."""
    if column == "outcome":
        return TARGET_MAP[str(value).strip().lower()]
    if not isinstance(value, str):
        return float(value) if value != -999 else np.nan
    token = value.strip().lower()
    if token in MISSING:
        return np.nan
    if token == "zero":
        return 0.0
    for unit in (" mg/dl", " mmhg", " kg/m2"):
        token = token.removesuffix(unit)
    return float(token.strip('"').replace(",", "."))


def load_data():
    """Read, parse and audit all source cells without dropping any rows."""
    raw = pd.read_excel(DATA, sheet_name="Data", header=1,
                        keep_default_na=False)
    raw.columns = raw.columns.str.strip()
    raw.columns = FEATURES + ["outcome"]
    data = pd.DataFrame(index=raw.index)
    audit = {}
    for column in raw:
        values = raw[column].map(lambda cell: parse(cell, column))
        text = raw[column].map(lambda cell: isinstance(cell, str))
        data[column] = values
        audit[column] = {
            "recovered": int((text & values.notna()).sum()),
            "missing_tokens": int(values.isna().sum()),
        }
    return data, {
        "raw_rows": len(raw),
        "recovered_total": sum(item["recovered"] for item in audit.values()),
        "missing_token_total": sum(item["missing_tokens"]
                                   for item in audit.values()),
        "audit_by_column": audit,
        "class_counts": class_counts(data.outcome),
        "exact_duplicate_rows": int(data.duplicated().sum()),
        "unique_exact_record_groups": int(data.drop_duplicates().shape[0]),
    }


def class_counts(target):
    """Return both class totals in stable string-key form."""
    return {str(label): int(target.eq(label).sum()) for label in (0, 1)}


def record_groups(data):
    """Assign identical parsed records one stable integer group."""
    keys = pd.util.hash_pandas_object(data, index=False)
    return pd.factorize(keys, sort=True)[0]


def grouped_split(x, y, groups, test_size):
    """Make a stratified holdout and keep duplicate groups on one side."""
    train_idx, test_idx = train_test_split(
        np.arange(len(y)), test_size=test_size, stratify=y,
        random_state=SEED,
    )
    train_set, test_set = set(train_idx), set(test_idx)
    group_series = pd.Series(groups)
    class_series = pd.Series(np.asarray(y))
    overlaps = sorted(set(groups[train_idx]) & set(groups[test_idx]))
    for group in overlaps:
        duplicate_rows = set(np.flatnonzero(groups == group))
        moving = duplicate_rows & test_set
        label = class_series.iloc[next(iter(duplicate_rows))]
        candidates = [
            idx for idx in train_idx
            if idx in train_set and class_series.iloc[idx] == label
            and np.sum(groups == groups[idx]) == 1
        ]
        if len(candidates) < len(moving):
            raise RuntimeError("Could not rebalance duplicate-safe split.")
        swap = set(candidates[:len(moving)])
        train_set = (train_set | moving) - swap
        test_set = (test_set | swap) - moving
    train_idx = np.array(sorted(train_set))
    test_idx = np.array(sorted(test_set))
    crossings = len(set(groups[train_idx]) & set(groups[test_idx]))
    assert crossings == 0
    return train_idx, test_idx, crossings


def clean_copy(features):
    """Mask descriptive values on a fresh copy, outside model partitions."""
    result = features.copy()
    for column in ZERO_COLUMNS:
        result[column] = result[column].replace(0, np.nan)
    result["age"] = result["age"].where(result.age.between(18, 100))
    return result


def save_figure(fig, filename):
    fig.savefig(FIGURES / f"{filename}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_eda(data, splits, audit):
    sns.set_theme(style="whitegrid")
    desc = clean_copy(data[FEATURES])
    fig, ax = plt.subplots(figsize=(10, 5))
    rows = [("Overall", data.outcome)] + [
        (f"{label} train", train_y) for label, train_y, _ in splits
    ] + [(f"{label} test", test_y) for label, _, test_y in splits]
    labels = []
    for name, target in rows:
        counts = target.value_counts()
        labels.append((name, int(counts.get(0, 0)), int(counts.get(1, 0))))
    y_pos = np.arange(len(labels))
    neg = np.array([row[1] for row in labels])
    pos = np.array([row[2] for row in labels])
    ax.barh(y_pos, neg, color=PAIRED[0], label="Negative")
    ax.barh(y_pos, pos, left=neg, color=PAIRED[1], label="Positive")
    ax.set_yticks(y_pos, [f"{name} (n={n0+n1})" for name, n0, n1 in labels])
    for i, (_, n0, n1) in enumerate(labels):
        ax.text(n0 + n1 + 8, i,
                f"Neg {n0} | Pos {n1} ({n1/(n0+n1):.1%})",
                va="center", fontsize=9)
    ax.set_xlim(0, max(neg + pos) * 1.55)
    ax.invert_yaxis()
    ax.set(title="Class counts by split", xlabel="Records")
    ax.legend()
    save_figure(fig, "eda_class_balance")

    fig, axes = plt.subplots(2, 4, figsize=(15, 8))
    for column, ax in zip(FEATURES, axes.flat):
        for label, color in ((0, PAIRED[0]), (1, PAIRED[1])):
            values = desc.loc[data.outcome.eq(label), column].dropna()
            values = np.sort(values.to_numpy())
            if len(values):
                ax.step(values, np.arange(1, len(values) + 1) / len(values),
                        where="post", color=color, label=f"Outcome {label}")
        ax.set_title(column.replace("_", " ").title())
        ax.set_ylabel("Empirical cumulative probability")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig, "eda_ecdf")

    corr = desc.assign(outcome=data.outcome).corr(method="pearson")
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, cmap=PAIRED_DIVERGING, vmin=-1, vmax=1, center=0,
                annot=True, fmt=".2f", ax=ax)
    ax.set_title("Pearson correlation")
    save_figure(fig, "eda_pearson")

    audit_frame = pd.DataFrame(audit["audit_by_column"]).T
    missing_before = audit_frame["missing_tokens"].astype(int)
    recovered = audit_frame["recovered"].astype(int)
    after_masking = missing_before.copy()
    zero_counts = {
        column: int(data[column].eq(0).sum())
        for column in ZERO_COLUMNS
    }
    for column, count in zero_counts.items():
        after_masking[column] += count
    after_masking["age"] += int(
        (data.age.lt(18) | data.age.gt(100)).sum()
    )
    audit_frame = pd.DataFrame({
        "Raw missing tokens": missing_before,
        "Recovered string values": recovered,
        "Missing after masking": after_masking,
    })
    fig, ax = plt.subplots(figsize=(13, 6))
    audit_frame.plot.bar(ax=ax, color=[PAIRED[1], PAIRED[3], PAIRED[7]],
                         width=.78)
    for container in ax.containers:
        labels = [f"{int(value)}" if value else ""
                  for value in container.datavalues]
        ax.bar_label(container, labels=labels, padding=2, fontsize=8)
    ax.set(title="Raw missingness, recovered strings and masked values",
           ylabel="Cell count", xlabel="Column")
    ax.tick_params(axis="x", rotation=25)
    ax.legend(title="Cell status", ncol=3, loc="lower center",
              bbox_to_anchor=(0.5, 1.2))
    ax.margins(y=.18)
    fig.tight_layout()
    save_figure(fig, "eda_recovery")


def make_pipeline(model):
    return Pipeline([
        ("masker", ClinicalMasker()),
        ("scaler", RobustScaler()),
        ("imputer", KNNImputer(n_neighbors=7)),
        ("model", model),
    ])


def get_metrics(y, prediction, probability):
    return {
        "mcc": matthews_corrcoef(y, prediction),
        "recall": recall_score(y, prediction, zero_division=0),
        "f1": f1_score(y, prediction, zero_division=0),
        "f2": fbeta_score(y, prediction, beta=2, zero_division=0),
        "pr_auc": average_precision_score(y, probability),
        "roc_auc": roc_auc_score(y, probability),
        "balanced_accuracy": balanced_accuracy_score(y, prediction),
        "precision": precision_score(y, prediction, zero_division=0),
        "accuracy": accuracy_score(y, prediction),
    }


def group_profiles(x, y, pred):
    """Summarise zero-masked observed test features by error type."""
    masked = clean_copy(x)
    fields = ["glucose", "bmi", "age", "diabetes_pedigree"]
    groups = {
        "tn": (y.eq(0) & (pred == 0)),
        "fp": (y.eq(0) & (pred == 1)),
        "fn": (y.eq(1) & (pred == 0)),
        "tp": (y.eq(1) & (pred == 1)),
    }
    result = {}
    for name, selector in groups.items():
        sample = masked.loc[selector, fields]
        result[name] = {
            "count": len(sample),
            "means": {field: float(value) if pd.notna(value) else None
                      for field, value in sample.mean().items()},
            "observed_n": {field: int(value)
                           for field, value in sample.count().items()},
        }
    return result


def plot_model(result, model, name, split, x_train, y_train, groups):
    cm = result["confusion_counts"]
    matrix = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Paired", cbar=False,
                xticklabels=["Negative", "Positive"],
                yticklabels=["Negative", "Positive"], ax=ax)
    ax.set(xlabel="Predicted", ylabel="Observed",
           title=f"{name} confusion matrix ({split})")
    save_figure(fig, f"cm_{name}_{split.replace('/', '_')}")

    importance = model.named_steps["model"].feature_importances_
    result["feature_importances"] = dict(zip(FEATURES, map(float, importance)))
    fig, ax = plt.subplots(figsize=(7, 5))
    pd.Series(importance, index=FEATURES).sort_values().plot.barh(
        ax=ax, color=PAIRED[0])
    ax.set(title=f"{name} feature importance ({split})", xlabel="Importance")
    save_figure(fig, f"importance_{name}_{split.replace('/', '_')}")

    ix_train, ix_val, _ = grouped_split(
        x_train, y_train, groups, .20)
    valid_cv = StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=SEED)
    splits = list(valid_cv.split(x_train, y_train, groups))
    intersections = [
        len(set(groups[a]) & set(groups[b])) for a, b in splits
    ]
    result["inner_diagnostic_group_crossings"] = 0
    result["inner_cv_group_crossings"] = intersections
    candidate_scores = []
    tree_counts = [25, 50, 100, 150, 200]
    for count in tree_counts:
        candidate = clone(model)
        candidate.set_params(model__n_estimators=count)
        candidate.fit(x_train.iloc[ix_train], y_train.iloc[ix_train])
        pred = candidate.predict(x_train.iloc[ix_val])
        candidate_scores.append(matthews_corrcoef(y_train.iloc[ix_val], pred))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(tree_counts, candidate_scores, marker="o", color=PAIRED[3])
    ax.set(xlabel="Tree count", ylabel="Inner validation MCC",
           title=f"{name} convergence ({split})")
    save_figure(fig, f"convergence_{name}_{split.replace('/', '_')}")


def safe_params(model):
    params = model.get_params()
    for key, value in params.items():
        if isinstance(value, float) and not np.isfinite(value):
            params[key] = "NaN"
    return params


def run_split(data, groups, label, size):
    x, y = data[FEATURES], data.outcome
    train_idx, test_idx, outer_crossings = grouped_split(x, y, groups, size)
    x_train, x_test = x.iloc[train_idx], x.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    train_groups = groups[train_idx]
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_splits = list(cv.split(x_train, y_train, train_groups))
    cv_crossings = [
        len(set(train_groups[a]) & set(train_groups[b]))
        for a, b in cv_splits
    ]
    result = {
        "train_shape": list(x_train.shape),
        "test_shape": list(x_test.shape),
        "train_class_counts": class_counts(y_train),
        "test_class_counts": class_counts(y_test),
        "outer_group_crossings": outer_crossings,
        "cv_group_crossings": cv_crossings,
        "models": {},
    }
    specs = {
        "rf": (RandomForestClassifier(random_state=SEED, n_jobs=1),
               {"model__n_estimators": [100, 200, 300],
                "model__max_depth": [None, 8, 14],
                "model__min_samples_leaf": [1, 4]}),
        "xgb": (XGBClassifier(random_state=SEED, n_jobs=1,
                              eval_metric="logloss"),
                {"model__n_estimators": [75, 125, 200],
                 "model__max_depth": [2, 4],
                 "model__learning_rate": [.03, .1]}),
    }
    for name, (estimator, grid) in specs.items():
        baseline = make_pipeline(estimator).fit(x_train, y_train)
        search = GridSearchCV(make_pipeline(clone(estimator)), grid, cv=cv_splits,
                              scoring=SCORER, n_jobs=1, return_train_score=True)
        search.fit(x_train, y_train)
        fitted = search.best_estimator_
        models = {}
        for label_kind, pipe in (("baseline", baseline), ("tuned", fitted)):
            pred = pipe.predict(x_test)
            prob = pipe.predict_proba(x_test)[:, 1]
            test_metrics = get_metrics(y_test, pred, prob)
            train_pred = pipe.predict(x_train)
            train_metrics = get_metrics(
                y_train, train_pred, pipe.predict_proba(x_train)[:, 1])
            cv_values = search.cv_results_["mean_test_score"]
            cv_mean = float(search.best_score_) if label_kind == "tuned" else None
            models[label_kind] = {
                "best_params": safe_params(pipe.named_steps["model"]),
                "train_metrics": train_metrics,
                "cv_mcc_mean": cv_mean,
                "cv_to_test_mcc_gap": (test_metrics["mcc"] - cv_mean
                                       if cv_mean is not None else None),
                "test_metrics": test_metrics,
                "confusion_counts": confusion(
                    y_test, pred),
                "error_profiles": group_profiles(x_test, y_test, pred),
            }
            if label_kind == "tuned":
                plot_model(models[label_kind], pipe, name, label, x_train,
                           y_train, train_groups)
        result["models"][name] = models
    return result


def confusion(y, pred):
    values = confusion_matrix(y, pred, labels=[0, 1]).ravel().tolist()
    return dict(zip(("tn", "fp", "fn", "tp"), values))


def main():
    FIGURES.mkdir(exist_ok=True)
    data, audit = load_data()
    assert len(data) == 776 and audit["exact_duplicate_rows"] == 8
    groups = np.asarray(record_groups(data))
    split_specs = [("80/20", .20), ("65/35", .35)]
    visual_splits = []
    for label, size in split_specs:
        train, test, crossings = grouped_split(
            data[FEATURES], data.outcome, groups, size)
        visual_splits.append((label, data.outcome.iloc[train],
                              data.outcome.iloc[test]))
        assert crossings == 0
    plot_eda(data, visual_splits, audit)
    results = {
        label: run_split(data, groups, label, size)
        for label, size in split_specs
    }
    audit["all_duplicate_crossing_checks_zero"] = all(
        not result["outer_group_crossings"]
        and not any(result["cv_group_crossings"])
        and all(
            not any(model["tuned"]["inner_cv_group_crossings"])
            for model in result["models"].values()
        )
        for result in results.values()
    )
    output = {"seed": SEED, "data": audit, "splits": results}
    (ROOT / "results_summary.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n")
    for split, info in results.items():
        for model, variants in info["models"].items():
            print(split, model, variants["tuned"]["test_metrics"])


if __name__ == "__main__":
    main()
