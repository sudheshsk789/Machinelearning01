# Diabetes classification

Install packages with `python3 -m pip install -r requirements.txt`,
then run `python3 main.py` from this directory.

The analysis reads `../data/MLNN_assignment_data_2026A.xlsx`, retains
all 776 rows, and groups exact duplicate records together in holdouts
and cross-validation folds. Preprocessing is fitted within the training
pipeline. Outputs include the cleaning audit and model metrics in
`results_summary.json`, plus 300 DPI EDA and model PNGs in `figures/`.
