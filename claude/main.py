"""MCC-focused Random Forest vs XGBoost on all 776 diabetes records.

All 776 rows are kept, including 8 exact duplicates. To stop a
duplicate from sitting on both sides of any boundary, every row gets an
exact-record group ID before splitting, and every partition is
group-aware:

* outer stratified group splits 80/20 and 65/35 (seed 19);
* ``StratifiedGroupKFold(5)`` folds for cross-validation and tuning;
* the inner hold-out used by the convergence curves.

The crossing count at each boundary is checked and saved to
``results_summary.json``.

Model pipeline, fitted on training rows only:
``ClinicalMasker -> RobustScaler -> KNNImputer(7) -> classifier``.

Run ``python3 main.py``; figures land in ``figures/``.
"""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    make_scorer,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedGroupKFold,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Config:
    """Experiment constants."""

    seed: int = 19
    excel: Path = HERE.parent / "data" / "MLNN_assignment_data_2026A.xlsx"
    sheet: str = "Data"
    splits: tuple[tuple[str, float], ...] = (("80/20", 0.20), ("65/35", 0.35))
    n_folds: int = 5
    knn_k: int = 7
    age_range: tuple[float, float] = (18.0, 100.0)
    inner_share: float = 0.20
    perm_repeats: int = 15
    palette: str = "Paired"
    dpi: int = 300
    figures: Path = HERE / "figures"
    summary: Path = HERE / "results_summary.json"


CONFIG = Config()

RENAME = {
    "Pregnancies ": "Pregnancies",
    "glucose_level (mg/dL)": "Glucose",
    "Blood Pressure": "BloodPressure",
    "SKIN_THICKNESS": "SkinThickness",
    "Insulin (mu U/ml)": "Insulin",
    "BMI": "BMI",
    "Diabetes_Pedigree_Func": "DiabetesPedigreeFunction",
    " Age ": "Age",
    "Outcome / Target": "Outcome",
}
TARGET = "Outcome"
FEATURES = [c for c in RENAME.values() if c != TARGET]
ZERO_AS_MISSING = (
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
)
MISSING_TEXT = {"?", "n/a", "na", "null", "none", "missing", "-999", ""}
TARGET_TEXT = {
    "1": 1, "yes": 1, "pos": 1, "positive": 1, "true": 1,
    "0": 0, "no": 0, "neg": 0, "negative": 0, "false": 0,
}  # fmt: skip

PAIRED = sns.color_palette("Paired", 12)
NEG, POS = PAIRED[1], PAIRED[5]  # dark blue, dark red
MCC = make_scorer(matthews_corrcoef)

GRIDS: dict[str, dict[str, list[Any]]] = {
    "RandomForest": {
        "model__n_estimators": [150, 300],
        "model__max_depth": [4, 8, None],
        "model__min_samples_leaf": [2, 5],
        "model__class_weight": [None, "balanced_subsample"],
    },
    "XGBoost": {
        "model__n_estimators": [100, 250],
        "model__max_depth": [3, 5],
        "model__learning_rate": [0.05, 0.15],
        "model__min_child_weight": [1, 4],
    },
}


# ---------------------------------------------------------------------------
# Stage 1: parse and recover
# ---------------------------------------------------------------------------
def _is_num(cell: object) -> bool:
    return isinstance(cell, (int, float)) and not isinstance(cell, bool)


def read_raw(cfg: Config = CONFIG) -> pd.DataFrame:
    """Sheet as raw objects; the first Excel row is blank."""
    raw = pd.read_excel(
        cfg.excel,
        sheet_name=cfg.sheet,
        header=1,
        dtype=object,
        keep_default_na=False,
    )
    absent = set(RENAME) - set(raw.columns)
    if absent:
        raise KeyError(f"Missing expected columns: {sorted(absent)}")
    return raw.rename(columns=RENAME)[list(RENAME.values())]


def recover_feature(raw: pd.Series) -> tuple[pd.Series, dict[str, int]]:
    """Float column plus counts of numeric, rescued and missing cells."""
    numeric = raw.map(_is_num)
    text = raw[~numeric].astype(str).str.strip()
    missing = text.str.lower().isin(MISSING_TEXT)
    rescued = pd.to_numeric(
        text[~missing]
        .str.strip("\"'")
        .str.replace(r"\s*(mg/dl|mmhg|kg/m2)$", "", case=False, regex=True)
        .str.replace(",", ".", regex=False)
        .str.replace(r"^zero$", "0", case=False, regex=True),
        errors="raise",
    )
    out = pd.Series(np.nan, index=raw.index, name=raw.name)
    out[numeric] = raw[numeric].astype(float)
    out[rescued.index] = rescued
    sentinel = out.eq(-999)
    out[sentinel] = np.nan
    return out, {
        "numeric_cells": int(numeric.sum() - sentinel.sum()),
        "recovered_text_cells": len(rescued),
        "missing_markers": int(missing.sum() + sentinel.sum()),
    }


def recover_target(raw: pd.Series) -> tuple[pd.Series, dict[str, Any]]:
    numeric = raw.map(_is_num)
    words = raw[~numeric].astype(str).str.strip().str.lower()
    unknown = set(words) - set(TARGET_TEXT)
    if unknown:
        raise ValueError(f"Unmapped target text: {sorted(unknown)}")
    out = pd.Series(0, index=raw.index, dtype=int, name=raw.name)
    out[numeric] = raw[numeric].astype(int)
    out[words.index] = words.map(TARGET_TEXT).astype(int)
    spellings = raw[~numeric].map(repr).value_counts()
    return out, {
        "numeric_cells": int(numeric.sum()),
        "recovered_text_cells": len(words),
        "missing_markers": 0,
        "spellings": {k: int(v) for k, v in sorted(spellings.items())},
    }


def recover(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Parse every column; return the frame and a recovery log."""
    cols, log = {}, {}
    for name in FEATURES:
        cols[name], log[name] = recover_feature(raw[name])
    cols[TARGET], log[TARGET] = recover_target(raw[TARGET])
    frame = pd.DataFrame(cols)
    feat = sum(log[c]["recovered_text_cells"] for c in FEATURES)
    tgt = log[TARGET]["recovered_text_cells"]
    return frame, {
        "per_column": log,
        "recovered_feature_cells": feat,
        "recovered_target_cells": tgt,
        "recovered_total_cells": feat + tgt,
        "missing_markers_total": sum(
            v["missing_markers"] for v in log.values()
        ),
        "target_spelling_count": len(log[TARGET]["spellings"]),
    }


def record_groups(frame: pd.DataFrame) -> pd.Series:
    """Exact-record group ID: identical rows share one ID."""
    digest = pd.util.hash_pandas_object(
        frame[FEATURES + [TARGET]], index=False
    )
    ids, _ = pd.factorize(digest)
    return pd.Series(ids, index=frame.index, name="record_group")


# ---------------------------------------------------------------------------
# Stage 2: duplicate-safe partitions
# ---------------------------------------------------------------------------
class Partition(NamedTuple):
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    g_train: pd.Series
    g_test: pd.Series


def group_stratified_split(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    test_share: float,
    seed: int,
) -> Partition:
    """Stratified split that keeps each record group on one side.

    The test size is ``ceil(test_share * n)`` and each class gets its
    largest-remainder share, as in ``train_test_split``. Groups of each
    class are taken in a seeded random order while they still fit.
    """
    n = len(y)
    n_test = math.ceil(test_share * n)
    per_class = y.value_counts().sort_index()
    exact = per_class * n_test / n
    quota = np.floor(exact).astype(int)
    for cls in (
        (exact - quota)
        .sort_values(ascending=False)
        .index[: n_test - int(quota.sum())]
    ):
        quota[cls] += 1

    rng = np.random.RandomState(seed)
    by_group = (
        pd.DataFrame({"g": groups.to_numpy(), "y": y.to_numpy()})
        .groupby("g")
        .agg(size=("y", "size"), label=("y", "first"))
    )
    chosen: list[int] = []
    for cls in per_class.index:
        pool = by_group[by_group["label"] == cls]
        need = int(quota[cls])
        for i in rng.permutation(len(pool)):
            size = int(pool["size"].iloc[i])
            if size <= need:
                chosen.append(int(pool.index[i]))
                need -= size
            if need == 0:
                break
        if need:
            raise RuntimeError(f"could not fill class {cls} test quota")
    test = groups.isin(chosen).to_numpy()
    return Partition(
        X[~test], X[test], y[~test], y[test], groups[~test], groups[test]
    )


def crossing(
    X_a: pd.DataFrame,
    y_a: pd.Series,
    g_a: pd.Series,
    X_b: pd.DataFrame,
    y_b: pd.Series,
    g_b: pd.Series,
) -> dict[str, int]:
    """Shared group IDs and B rows with an exact copy in A."""

    def records(X, y):
        return map(tuple, pd.concat([X, y], axis=1).fillna(-1.0).to_numpy())

    seen = set(records(X_a, y_a))
    return {
        "shared_groups": len(set(g_a) & set(g_b)),
        "exact_copy_rows": sum(r in seen for r in records(X_b, y_b)),
    }


def fold_crossings(
    folds: list[tuple[np.ndarray, np.ndarray]],
    part: Partition,
) -> list[dict[str, int]]:
    X, y, g = part.X_train, part.y_train, part.g_train
    return [
        crossing(
            X.iloc[tr],
            y.iloc[tr],
            g.iloc[tr],
            X.iloc[va],
            y.iloc[va],
            g.iloc[va],
        )
        for tr, va in folds
    ]


# ---------------------------------------------------------------------------
# Stage 3: leak-free pipeline
# ---------------------------------------------------------------------------
class ClinicalMasker(BaseEstimator, TransformerMixin):
    """Biological zeros and out-of-range ages to NaN (learns nothing)."""

    def __init__(
        self,
        zero_cols: tuple[str, ...] = ZERO_AS_MISSING,
        age_range: tuple[float, float] = CONFIG.age_range,
    ):
        self.zero_cols = zero_cols
        self.age_range = age_range

    def fit(self, X: pd.DataFrame, y: Any = None) -> ClinicalMasker:
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        zc = list(self.zero_cols)
        out[zc] = out[zc].mask(out[zc].eq(0))
        lo, hi = self.age_range
        out["Age"] = out["Age"].where(out["Age"].between(lo, hi))
        return out

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return self.feature_names_in_


def make_pipeline(model: BaseEstimator) -> Pipeline:
    """Masker -> RobustScaler -> KNNImputer(7) -> model.

    Scaling comes first so KNN distances do not depend on units, and
    median/IQR scaling resists the skew in Insulin and DPF.
    """
    return Pipeline(
        [
            ("mask", ClinicalMasker()),
            ("scale", RobustScaler()),
            ("impute", KNNImputer(n_neighbors=CONFIG.knn_k)),
            ("model", model),
        ]
    )


def base_models(seed: int = CONFIG.seed) -> dict[str, BaseEstimator]:
    return {
        "RandomForest": RandomForestClassifier(random_state=seed, n_jobs=1),
        "XGBoost": XGBClassifier(
            random_state=seed, n_jobs=1, eval_metric="logloss"
        ),
    }


# ---------------------------------------------------------------------------
# Stage 4: metrics
# ---------------------------------------------------------------------------
METRICS = (
    "mcc",
    "recall",
    "f1",
    "f2",
    "pr_auc",
    "roc_auc",
    "balanced_accuracy",
    "precision",
    "accuracy",
)
CV_SCORING = {
    "mcc": MCC,
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
}


def evaluate(model: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict:
    """All metrics (MCC and recall first) plus confusion counts."""
    pred = model.predict(X)
    prob = model.predict_proba(X)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    values = {
        "mcc": matthews_corrcoef(y, pred),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "f2": fbeta_score(y, pred, beta=2, zero_division=0),
        "pr_auc": average_precision_score(y, prob),
        "roc_auc": roc_auc_score(y, prob),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "accuracy": accuracy_score(y, pred),
    }
    result: dict[str, Any] = {m: round(float(values[m]), 4) for m in METRICS}
    result["confusion"] = {
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)
    }  # fmt: skip
    return result


def gap(cv: dict[str, float], test: dict[str, Any]) -> dict[str, float]:
    """CV mean minus test (positive = CV looked better than test)."""
    return {k: round(cv[k] - test[k], 4) for k in CV_SCORING}


# ---------------------------------------------------------------------------
# Stage 5: one split
# ---------------------------------------------------------------------------
def fit_split(
    data: pd.DataFrame, groups: pd.Series, label: str, share: float
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Group split, crossing checks, default and tuned models."""
    part = group_stratified_split(
        data[FEATURES], data[TARGET], groups, share, CONFIG.seed
    )
    outer = crossing(
        part.X_train, part.y_train, part.g_train,
        part.X_test, part.y_test, part.g_test,
    )  # fmt: skip
    sgkf = StratifiedGroupKFold(
        n_splits=CONFIG.n_folds, shuffle=True, random_state=CONFIG.seed
    )
    folds = list(sgkf.split(part.X_train, part.y_train, part.g_train))
    per_fold = fold_crossings(folds, part)
    assert outer == {"shared_groups": 0, "exact_copy_rows": 0}
    assert all(
        f["shared_groups"] == f["exact_copy_rows"] == 0 for f in per_fold
    )

    record: dict[str, Any] = {
        "n_train": len(part.y_train),
        "n_test": len(part.y_test),
        "train_classes": {
            str(k): int(v)
            for k, v in part.y_train.value_counts().sort_index().items()
        },
        "test_classes": {
            str(k): int(v)
            for k, v in part.y_test.value_counts().sort_index().items()
        },
        "duplicate_rows_train": int(part.X_train.duplicated().sum()),
        "duplicate_rows_test": int(part.X_test.duplicated().sum()),
        "crossings": {"outer_train_test": outer, "cv_folds": per_fold},
        "models": {},
    }
    tuned: dict[str, Pipeline] = {}
    for name, model in base_models().items():
        print(f"  [{label}] {name}: default CV, grid search")
        default = make_pipeline(model)
        cv_res = cross_validate(
            default,
            part.X_train,
            part.y_train,
            cv=folds,
            scoring=CV_SCORING,
            n_jobs=1,
        )
        cv_default = {
            k: round(float(np.mean(cv_res[f"test_{k}"])), 4)
            for k in CV_SCORING
        }
        default.fit(part.X_train, part.y_train)
        test_default = evaluate(default, part.X_test, part.y_test)

        grid = GridSearchCV(
            make_pipeline(clone(model)),
            GRIDS[name],
            scoring=CV_SCORING,
            refit="mcc",
            cv=folds,
            n_jobs=1,
        )
        grid.fit(part.X_train, part.y_train)
        best = grid.best_estimator_
        tuned[name] = best
        i = grid.best_index_
        cv_tuned = {
            k: round(float(grid.cv_results_[f"mean_test_{k}"][i]), 4)
            for k in CV_SCORING
        }
        test_tuned = evaluate(best, part.X_test, part.y_test)
        record["models"][name] = {
            "default": {
                "cv_mean": cv_default,
                "train_refit": evaluate(default, part.X_train, part.y_train),
                "test": test_default,
                "cv_minus_test": gap(cv_default, test_default),
            },
            "tuned": {
                "candidates": len(grid.cv_results_["params"]),
                "fits": len(grid.cv_results_["params"]) * len(folds),
                "best_params": {
                    k.replace("model__", ""): v
                    for k, v in grid.best_params_.items()
                },
                "cv_mean": cv_tuned,
                "cv_mcc_std": round(
                    float(grid.cv_results_["std_test_mcc"][i]), 4
                ),
                "train_refit": evaluate(best, part.X_train, part.y_train),
                "test": test_tuned,
                "cv_minus_test": gap(cv_tuned, test_tuned),
            },
        }
    return record, {"part": part, "tuned": tuned}


# ---------------------------------------------------------------------------
# Stage 6: figures
# ---------------------------------------------------------------------------
def save(fig: plt.Figure, name: str, saved: list[str]) -> None:
    CONFIG.figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        CONFIG.figures / name,
        dpi=CONFIG.dpi,
        bbox_inches="tight",
        metadata={"Software": None},
    )
    plt.close(fig)
    saved.append(f"figures/{name}")


def descriptive_view(data: pd.DataFrame) -> pd.DataFrame:
    """EDA-only copy with the same masking rules; never modelled."""
    return (
        ClinicalMasker()
        .fit(data[FEATURES])
        .transform(data[FEATURES])
        .assign(**{TARGET: data[TARGET]})
    )


def fig_class_counts(data, states, saved) -> None:
    rows = [("All rows", data[TARGET])]
    for label, st in states.items():
        rows += [
            (f"{label} train", st["part"].y_train),
            (f"{label} test", st["part"].y_test),
        ]
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(rows))
    neg = np.array([int((s == 0).sum()) for _, s in rows])
    pos = np.array([int((s == 1).sum()) for _, s in rows])
    bn = ax.bar(x - 0.2, neg, 0.4, color=NEG, label="Outcome 0")
    bp = ax.bar(x + 0.2, pos, 0.4, color=POS, label="Outcome 1")
    ax.bar_label(bn, padding=2, fontsize=9)
    ax.bar_label(bp, padding=2, fontsize=9)
    for i in range(len(rows)):
        ax.text(
            x[i],
            neg[i] * 1.10 + 12,
            f"{neg[i]}:{pos[i]}\n{neg[i] / pos[i]:.2f}:1",
            ha="center",
            fontsize=9,
            color="dimgray",
        )
    ax.set_xticks(x, [r[0].replace(" ", "\n") for r in rows])
    ax.set_ylim(0, neg.max() * 1.3)
    ax.set_ylabel("Records")
    ax.set_title("Class counts and negative:positive ratio (all 776 records)")
    ax.legend(frameon=False, loc="upper right")
    sns.despine(ax=ax)
    save(fig, "eda_1_class_counts_ratio.png", saved)


def fig_ecdf(view, saved) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    for ax, col in zip(axes.ravel(), FEATURES):
        sns.ecdfplot(
            data=view,
            x=col,
            hue=TARGET,
            palette={0: NEG, 1: POS},
            ax=ax,
        )
        ax.set_title(f"{col} (observed n={int(view[col].notna().sum())})")
        ax.set_ylabel("Cumulative share")
    fig.suptitle(
        "ECDF by outcome (biological zeros and ages outside 18-100 masked)",
        y=1.01,
    )
    fig.tight_layout()
    save(fig, "eda_2_ecdf_by_outcome.png", saved)


def fig_pearson(view, saved) -> None:
    corr = view[FEATURES + [TARGET]].corr(method="pearson")
    cmap = sns.blend_palette([PAIRED[1], "white", PAIRED[5]], as_cmap=True)
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(
        corr,
        cmap=cmap,
        vmin=-1,
        vmax=1,
        annot=True,
        fmt=".2f",
        square=True,
        linewidths=0.5,
        cbar_kws={"label": "Pearson r", "shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Pearson correlation (pairwise observed, masked copy)")
    save(fig, "eda_3_pearson_heatmap.png", saved)


def fig_missing(recovery, view, saved) -> dict[str, dict[str, int]]:
    log = recovery["per_column"]
    table = pd.DataFrame(
        {
            "Missing markers in Excel": [
                log[c]["missing_markers"] for c in FEATURES
            ],
            "Text anomalies recovered": [
                log[c]["recovered_text_cells"] for c in FEATURES
            ],
            "Missing after masking": [
                int(view[c].isna().sum()) for c in FEATURES
            ],
        },
        index=FEATURES,
    )
    fig, ax = plt.subplots(figsize=(13, 5.5))
    table.plot.bar(ax=ax, color=[PAIRED[0], PAIRED[1], PAIRED[5]], width=0.8)
    for cont in ax.containers:
        ax.bar_label(cont, fontsize=8, padding=1)
    ax.set_ylabel("Cells (of 776 rows)")
    ax.set_title(
        "Before vs after: raw missing markers and rescued text "
        "against missingness after zero/age masking"
    )
    ax.tick_params(axis="x", rotation=20)
    ax.legend(frameon=False)
    sns.despine(ax=ax)
    save(fig, "eda_4_missing_before_after.png", saved)
    return {c: {k: int(v) for k, v in table.loc[c].items()} for c in FEATURES}


def fig_confusions(records, states, saved) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    cmap = sns.light_palette(PAIRED[1], as_cmap=True)
    for r, (label, st) in enumerate(states.items()):
        part = st["part"]
        for c, name in enumerate(("RandomForest", "XGBoost")):
            cm = confusion_matrix(
                part.y_test,
                st["tuned"][name].predict(part.X_test),
                labels=[0, 1],
            )
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap=cmap,
                cbar=False,
                square=True,
                annot_kws={"size": 14},
                xticklabels=["Pred 0", "Pred 1"],
                yticklabels=["True 0", "True 1"],
                ax=axes[r, c],
            )
            t = records[label]["models"][name]["tuned"]["test"]
            axes[r, c].set_title(
                f"{label} tuned {name}\n"
                f"MCC {t['mcc']:.3f} | recall {t['recall']:.3f}"
            )
    fig.tight_layout()
    save(fig, "confusion_tuned_paired.png", saved)


# ---------------------------------------------------------------------------
# Stage 7: convergence, importance, error profile
# ---------------------------------------------------------------------------
def inner_holdout(part: Partition) -> tuple[Partition, dict[str, int]]:
    """Group-safe validation slice cut from the training rows only."""
    inner = group_stratified_split(
        part.X_train,
        part.y_train,
        part.g_train,
        CONFIG.inner_share,
        CONFIG.seed,
    )
    check = crossing(
        inner.X_train, inner.y_train, inner.g_train,
        inner.X_test, inner.y_test, inner.g_test,
    )  # fmt: skip
    assert check == {"shared_groups": 0, "exact_copy_rows": 0}
    return inner, check


def xgb_curve(st: dict[str, Any], rounds: int = 500) -> dict[str, Any]:
    inner, check = inner_holdout(st["part"])
    tuned = st["tuned"]["XGBoost"]
    prep = clone(tuned[:-1]).fit(inner.X_train, inner.y_train)
    A, B = prep.transform(inner.X_train), prep.transform(inner.X_test)
    params = {
        **tuned.named_steps["model"].get_params(),
        "n_estimators": rounds,
    }
    booster = XGBClassifier(**params)
    booster.fit(
        A, inner.y_train, eval_set=[(A, inner.y_train), (B, inner.y_test)],
        verbose=False,
    )  # fmt: skip
    hist = booster.evals_result()
    val = hist["validation_1"]["logloss"]
    return {
        "train": [round(v, 5) for v in hist["validation_0"]["logloss"]],
        "validation": [round(v, 5) for v in val],
        "best_round": int(np.argmin(val)) + 1,
        "best_validation_logloss": round(float(min(val)), 4),
        "tuned_n_estimators": int(tuned.named_steps["model"].n_estimators),
        "inner_holdout_crossing": check,
    }


def rf_curve(st: dict[str, Any]) -> dict[str, Any]:
    inner, check = inner_holdout(st["part"])
    tuned = st["tuned"]["RandomForest"]
    prep = clone(tuned[:-1]).fit(inner.X_train, inner.y_train)
    A, B = prep.transform(inner.X_train), prep.transform(inner.X_test)
    params = tuned.named_steps["model"].get_params()
    trees, val_mcc, oob_mcc = [], [], []
    for n in range(25, 501, 25):
        forest = RandomForestClassifier(
            **{**params, "n_estimators": n, "oob_score": True}
        )
        forest.fit(A, inner.y_train)
        oob_pred = forest.oob_decision_function_.argmax(axis=1)
        trees.append(n)
        val_mcc.append(
            round(float(matthews_corrcoef(inner.y_test, forest.predict(B))), 4)
        )
        oob_mcc.append(
            round(float(matthews_corrcoef(inner.y_train, oob_pred)), 4)
        )
    return {
        "trees": trees,
        "grouped_validation_mcc": val_mcc,
        "oob_mcc": oob_mcc,
        "tuned_n_estimators": int(tuned.named_steps["model"].n_estimators),
        "inner_holdout_crossing": check,
        "oob_note": (
            "OOB rows are not group-aware: a duplicate's twin can be in "
            "the bootstrap sample, so OOB MCC may read slightly high."
        ),
    }


def fig_convergence(curves: dict[str, dict], saved: list[str]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, (label, cur) in zip(axes, curves.items()):
        x = cur["xgboost"]
        r = np.arange(1, len(x["train"]) + 1)
        ax.plot(r, x["train"], color=PAIRED[0], lw=2, label="Inner train")
        ax.plot(r, x["validation"], color=PAIRED[1], lw=2,
                label="Grouped inner validation")  # fmt: skip
        ax.axvline(x["best_round"], color=PAIRED[5], ls="--", lw=1,
                   label=f"Best round {x['best_round']}")  # fmt: skip
        ax.axvline(x["tuned_n_estimators"], color="grey", ls=":", lw=1.2,
                   label=f"Tuned {x['tuned_n_estimators']}")  # fmt: skip
        ax.set_title(f"{label}: XGBoost log-loss")
        ax.set_xlabel("Boosting round")
        ax.legend(frameon=False)
    axes[0].set_ylabel("Log-loss")
    fig.tight_layout()
    save(fig, "convergence_xgboost_logloss.png", saved)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, (label, cur) in zip(axes, curves.items()):
        rf = cur["random_forest"]
        ax.plot(
            rf["trees"],
            rf["grouped_validation_mcc"],
            "o-",
            ms=3,
            color=PAIRED[1],
            label="Grouped inner validation",
        )
        ax.plot(
            rf["trees"],
            rf["oob_mcc"],
            "s--",
            ms=3,
            color=PAIRED[5],
            label="Out-of-bag",
        )
        ax.axvline(rf["tuned_n_estimators"], color="grey", ls=":", lw=1.2,
                   label=f"Tuned {rf['tuned_n_estimators']}")  # fmt: skip
        ax.set_title(f"{label}: Random Forest MCC vs trees")
        ax.set_xlabel("Number of trees")
        ax.legend(frameon=False, loc="lower right")
    axes[0].set_ylabel("MCC")
    fig.tight_layout()
    save(fig, "convergence_random_forest.png", saved)


def importances(label: str, st: dict[str, Any], saved: list[str]) -> dict:
    part = st["part"]
    out: dict[str, Any] = {}
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for r, name in enumerate(("RandomForest", "XGBoost")):
        model = st["tuned"][name]
        builtin = pd.Series(
            model.named_steps["model"].feature_importances_, index=FEATURES
        )
        perm = permutation_importance(
            model,
            part.X_test,
            part.y_test,
            scoring=MCC,
            n_repeats=CONFIG.perm_repeats,
            random_state=CONFIG.seed,
            n_jobs=1,
        )
        pm = pd.Series(perm.importances_mean, index=FEATURES)
        ps = pd.Series(perm.importances_std, index=FEATURES)
        b = builtin.sort_values()
        o = pm.sort_values().index
        axes[r, 0].barh(b.index, b.values, color=PAIRED[3])
        axes[r, 0].set_title(f"{name}: built-in importance")
        axes[r, 1].barh(o, pm[o], xerr=ps[o], color=PAIRED[9], ecolor="grey")
        axes[r, 1].axvline(0, color="black", lw=0.8)
        axes[r, 1].set_title(f"{name}: test permutation (MCC drop)")
        out[name] = {
            "builtin": {k: round(float(v), 4) for k, v in builtin.items()},
            "permutation_mcc_mean": {
                k: round(float(v), 4) for k, v in pm.items()
            },
            "permutation_mcc_std": {
                k: round(float(v), 4) for k, v in ps.items()
            },
        }
    fig.suptitle(f"Feature importance, tuned models, {label}", y=1.0)
    fig.tight_layout()
    save(fig, f"feature_importance_{label.replace('/', '_')}.png", saved)
    return out


def error_profile(st: dict[str, Any], name: str) -> dict[str, Any]:
    """Observed masked test values per confusion cell (no imputation)."""
    part = st["part"]
    model = st["tuned"][name]
    masked = model.named_steps["mask"].transform(part.X_test)
    pred = model.predict(part.X_test)
    truth = part.y_test.to_numpy()
    cells = {
        "TN": (truth == 0) & (pred == 0),
        "FP": (truth == 0) & (pred == 1),
        "FN": (truth == 1) & (pred == 0),
        "TP": (truth == 1) & (pred == 1),
    }
    report = {}
    for cell, mask in cells.items():
        sub = masked[mask]
        report[cell] = {
            "records": int(mask.sum()),
            "features": {
                f: {
                    "non_nan_n": int(sub[f].notna().sum()),
                    "mean": (
                        round(float(sub[f].mean()), 3)
                        if sub[f].notna().any()
                        else None
                    ),
                }
                for f in FEATURES
            },
        }
    return report


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def silence_known_blas_noise() -> None:
    """Mute one false-positive warning family, nothing else.

    On macOS Accelerate BLAS, the matmul inside sklearn's
    ``nan_euclidean_distances`` (used by KNNImputer) sets spurious
    divide/overflow flags. The imputed values were checked against a
    brute-force NumPy distance computation and are finite and identical
    to within 1e-10, so only that message from that module is ignored.
    """
    warnings.filterwarnings(
        "ignore",
        message=r".*encountered in matmul",
        category=RuntimeWarning,
        module=r"sklearn\.utils\.extmath",
    )


def main() -> None:
    silence_known_blas_noise()
    sns.set_theme(style="whitegrid", palette=CONFIG.palette)

    data, recovery = recover(read_raw())
    for col, log in recovery["per_column"].items():
        print(
            f"{col:<26} recovered={log['recovered_text_cells']:>4} "
            f"missing_markers={log['missing_markers']:>3}"
        )
    groups = record_groups(data)
    dup_rows = int(data.duplicated().sum())
    print(
        f"Recovered {recovery['recovered_total_cells']} cells "
        f"({recovery['recovered_feature_cells']} feature + "
        f"{recovery['recovered_target_cells']} target, "
        f"{recovery['target_spelling_count']} spellings); "
        f"{recovery['missing_markers_total']} missing markers; "
        f"{len(data)} records kept, {groups.nunique()} groups, "
        f"{dup_rows} exact duplicates"
    )
    assert recovery["recovered_total_cells"] == 722
    assert recovery["missing_markers_total"] == 157
    assert len(data) == 776 and groups.nunique() == 768 and dup_rows == 8

    records, states = {}, {}
    for label, share in CONFIG.splits:
        print(f"\nSplit {label}")
        records[label], states[label] = fit_split(data, groups, label, share)

    saved: list[str] = []
    view = descriptive_view(data)
    fig_class_counts(data, states, saved)
    fig_ecdf(view, saved)
    fig_pearson(view, saved)
    missing_table = fig_missing(recovery, view, saved)
    fig_confusions(records, states, saved)

    curves = {
        label: {"xgboost": xgb_curve(st), "random_forest": rf_curve(st)}
        for label, st in states.items()
    }
    fig_convergence(curves, saved)

    diagnostics = {}
    for label, st in states.items():
        records[label]["crossings"]["inner_holdout"] = curves[label][
            "xgboost"
        ]["inner_holdout_crossing"]
        xgb = {
            k: v
            for k, v in curves[label]["xgboost"].items()
            if k not in ("train", "validation")
        }
        diagnostics[label] = {
            "feature_importance": importances(label, st, saved),
            "error_profile": {n: error_profile(st, n) for n in st["tuned"]},
            "xgboost_convergence": xgb,
            "random_forest_convergence": curves[label]["random_forest"],
        }

    print(f"\n{'split':<6} {'model':<13} {'stage':<8}"
          + "".join(f"{m:>10}" for m in METRICS[:6]))  # fmt: skip
    for label, rec in records.items():
        for name, stages in rec["models"].items():
            for stage in ("default", "tuned"):
                t = stages[stage]["test"]
                cells = "".join(f"{t[m]:>10.3f}" for m in METRICS[:6])
                print(f"{label:<6} {name:<13} {stage:<8}{cells}")

    zero_check = {
        label: {
            "outer_exact_copy_rows": rec["crossings"]["outer_train_test"][
                "exact_copy_rows"
            ],
            "cv_fold_exact_copy_rows": [
                f["exact_copy_rows"] for f in rec["crossings"]["cv_folds"]
            ],
            "inner_holdout_exact_copy_rows": rec["crossings"]["inner_holdout"][
                "exact_copy_rows"
            ],
        }
        for label, rec in records.items()
    }
    summary = {
        "settings": {
            "seed": CONFIG.seed,
            "splits": dict(CONFIG.splits),
            "outer_split": "stratified group split on exact-record groups",
            "cv": "StratifiedGroupKFold(n_splits=5, shuffle=True, "
            "random_state=19)",
            "search": "GridSearchCV(scoring=make_scorer(matthews_corrcoef), "
            "n_jobs=1)",
            "pipeline": [
                (
                    "ClinicalMasker (Glucose/BP/Skin/Insulin/BMI zeros and "
                    "Age outside 18-100 to NaN)"
                ),
                "RobustScaler()",
                f"KNNImputer(n_neighbors={CONFIG.knn_k})",
                "RandomForestClassifier | XGBClassifier",
            ],
            "grids": {
                m: {k.replace("model__", ""): v for k, v in g.items()}
                for m, g in GRIDS.items()
            },
            "palette": CONFIG.palette,
            "dpi": CONFIG.dpi,
        },
        "data": {
            "source": CONFIG.excel.name,
            "records": len(data),
            "class_counts": {
                str(k): int(v)
                for k, v in data[TARGET].value_counts().sort_index().items()
            },
            "exact_duplicate_rows": dup_rows,
            "record_groups": int(groups.nunique()),
            "recovery": recovery,
            "missing_before_after": missing_table,
        },
        "zero_crossing_verification": zero_check,
        "splits": records,
        "diagnostics": diagnostics,
        "figures": saved,
    }
    CONFIG.summary.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"\nWrote {len(saved)} figures and {CONFIG.summary.name}")


if __name__ == "__main__":
    main()
