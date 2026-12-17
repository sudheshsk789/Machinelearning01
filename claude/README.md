# Diabetes classification on all 776 records (MCC-led)

Random Forest and XGBoost on the assignment spreadsheet. All 776 records
are kept, including 8 exact duplicates. The headline metrics are the
**Matthews correlation coefficient (MCC)**, which uses all four
confusion cells and stays honest under the 1.86:1 class imbalance, and
**recall**, the share of diabetic patients the model catches. F1, F2,
PR-AUC, ROC-AUC, balanced accuracy, precision, accuracy and TN/FP/FN/TP
counts are reported too.

## Run

```bash
pip install -r requirements.txt
python3 main.py
```

The data is read from `../data/MLNN_assignment_data_2026A.xlsx`. A run
takes about 50 seconds on a laptop CPU and writes `results_summary.json`
plus 9 PNG figures (300 DPI, `Paired` palette) to `figures/`. Repeated
runs give byte-identical files.

## Steps

1. **Recovery.** 722 text cells are converted: 396 feature cells
   (quotes, units, comma decimals, "zero") and 326 outcome cells in 10
   spellings, mapped to 0/1. 157 missing markers (`?`, `N/A`, `null`,
   `-999` and similar) become NaN. Unknown text stops the run.
2. **Duplicate-safe grouping.** No rows are dropped: there are 776
   records (505 negative, 271 positive). Before any split, each row gets
   an exact-record group ID from a hash of all its values, which gives
   768 groups. Every partition keeps a group on one side only:
   - outer stratified group splits 80/20 (620/156) and 65/35 (504/272),
     seed 19;
   - all 5 folds of
     `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=19)`,
     passed to `GridSearchCV` as a precomputed list;
   - the inner 80/20 hold-out used for the convergence curves.

   At each boundary, the script counts shared group IDs and rows with an
   exact copy on the other side, and asserts both are 0. The counts are
   saved under `zero_crossing_verification` in the JSON.
3. **EDA.** A separately masked copy feeds the charts and never reaches
   a model.
4. **Pipeline.** Each step is fitted on training rows or CV training
   folds only:
   - `ClinicalMasker`: zeros in Glucose, BloodPressure, SkinThickness,
     Insulin and BMI, and ages outside 18 to 100, become NaN. It is
     stateless.
   - `RobustScaler()`: applied before KNN, so neighbour distances do not
     depend on units and are less affected by skewed features such as
     Insulin.
   - `KNNImputer(n_neighbors=7)`.
   - `RandomForestClassifier` or `XGBClassifier`.
5. **Tuning.** Each model runs with library defaults (seed fixed) and is
   then tuned with `GridSearchCV(scoring=make_scorer(matthews_corrcoef),
   n_jobs=1)`. Random Forest has 24 candidates (120 fits) and XGBoost 16
   (80 fits). CV also records recall, F1 and ROC-AUC, so the JSON holds
   CV-minus-test gaps for each, plus refit training scores.
6. **Diagnostics.**
   - Paired confusion matrices.
   - XGBoost log-loss on the grouped inner hold-out.
   - Random Forest grouped-validation MCC and out-of-bag MCC against tree
     count. OOB is not group-aware, because a duplicate's twin can be in
     the bootstrap sample.
   - Built-in importance and test permutation importance (MCC drop).
   - TN/FP/FN/TP means of the masked test values, each with its non-NaN
     denominator.

## Grids

| Model | Grid |
|---|---|
| Random Forest | `n_estimators` 150/300, `max_depth` 4/8/None, `min_samples_leaf` 2/5, `class_weight` None/balanced_subsample |
| XGBoost | `n_estimators` 100/250, `max_depth` 3/5, `learning_rate` 0.05/0.15, `min_child_weight` 1/4 |

## Figures

| File | Content |
|---|---|
| `eda_1_class_counts_ratio.png` | Class counts and negative:positive ratio, overall and per split |
| `eda_2_ecdf_by_outcome.png` | ECDF of each feature by outcome |
| `eda_3_pearson_heatmap.png` | Pearson correlation |
| `eda_4_missing_before_after.png` | Excel missing markers and rescued text vs missingness after masking |
| `confusion_tuned_paired.png` | Tuned RF and XGBoost, both splits |
| `convergence_xgboost_logloss.png` | XGBoost log-loss curves |
| `convergence_random_forest.png` | RF validation and OOB MCC |
| `feature_importance_80_20.png`, `feature_importance_65_35.png` | Built-in and permutation importance |

## Note on one muted warning

On macOS with Accelerate BLAS, the distance step inside `KNNImputer`
raises false "divide by zero / overflow in matmul" RuntimeWarnings. A
brute-force NumPy re-implementation of the imputation gave the same
values to within 2e-16, and all outputs are finite. The script mutes
only that message from `sklearn.utils.extmath`. No other warnings are
filtered, and a run prints none.
