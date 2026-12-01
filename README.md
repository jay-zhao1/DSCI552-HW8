# USC DSCI 552 Homework 8

This directory contains an executed English notebook, an English PDF report, reproducible Python sources, and actual experiment CSVs. The supplied `Homework8.pdf` and `Homework 8 Data.zip` are preserved. The program reads all three required data members directly from the ZIP; the existing extracted folder is not used.

## Deliverables

The submission ZIP includes both required results CSVs, the report, the executed notebook, the original inputs, and the files needed to reproduce and verify the results.

- `DSCI552_HW8.ipynb`: complete code, executed outputs, pilot log, all 30 Q1 rounds, all 50 paired Q2 trials, figures, and validation.
- `DSCI552_HW8_Report.pdf`: concise methods, all required average metrics, representative train/test ROC and confusion matrices for all four methods, learning curve, actual conclusions, and references. The build asserts a maximum of 20 pages; the measured count is in `results/report_page_count.txt`.
- `results/q1_metrics.csv`: 240 rows, one per run/method/split, with accuracy, precision, recall, F1 and AUC.
- `results/q2_errors.csv`: 9,000 rows, one per trial/method/pool size, including test error, chosen C and fold audits (4,500 rows per method).
- `results/q1_summary.csv`, `results/q2_summary.csv`: averages computed from the corresponding raw results; Q2 also includes sample SD and count.
- `results/q1_audit.csv`: selected C values, label counts, k-means votes/inertia and spectral matching agreement per round.
- `results/q1_splits.csv`, `results/q1_pseudo_labels.csv`, `results/q1_representative_predictions.csv`: split indices, all self-training pseudo-label steps, and figure source data.
- `results/q2_split.csv`, `results/q2_audit.csv`, `results/q2_acquisition_order.csv`: fixed split, initial-pool redraws, trial and tie seeds, counts of random active batches, and full acquisition sequences. Row indices are zero-based.
- `results/q2_solver_checks.csv`: independently verified KKT residuals for any solver-limit fits, with raw JSONL records in `results/solver_checks/`.
- `results/config.json`: seeds, grid, exact package versions and SHA256 of the three ZIP members.
- `results/validation.json`, `results/final_verification.json`: machine-readable checks. `results/pilot/` and `results/pilot.log` retain the small-scale trial, excluded from final averages; `results/numerical_check/` holds the six additional full-path numerical checks, also excluded.
- `figures/`: the four Q1 diagnostic figures and Q2 mean learning curve.

## Dependencies and setup

Use Python 3.12 (the actual interpreter and exact versions are saved in `results/config.json`). Required packages are NumPy, pandas, scikit-learn, SciPy, Matplotlib, threadpoolctl, nbformat, nbclient, ipykernel, reportlab, pypdf and Pillow. The primary analysis uses Python, NumPy, pandas, scikit-learn and Matplotlib. ReportLab creates the report; PDF rendering tools are only needed for visual verification.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Reproduce from this directory

```bash
mkdir -p results
.venv/bin/python run_pilot.py > results/pilot.log 2>&1
.venv/bin/python check_q2_path.py > results/q2_path_check.log 2>&1
.venv/bin/python build_notebook.py
.venv/bin/python execute_notebook.py > results/execution.log 2>&1
.venv/bin/python finalize.py
.venv/bin/python build_report.py
.venv/bin/python verify_delivery.py
```

The notebook executes the **full experiments**, rather than loading cached experiment results. It may take several minutes or longer depending on hardware. Running it overwrites generated outputs. `execute_notebook.py` chooses the current Python interpreter for the Jupyter kernel, uses the working directory for relative paths, and writes the executed notebook even if a cell fails. A successful run has no error output and all code cells have execution counts. Six independent Q2 trial processes run concurrently; each fit uses one numerical thread. The importable worker in `hw8.py` supports the macOS multiprocessing spawn method; the notebook includes its complete source as well.

`finalize.py` appends a data-derived English synthesis and records the dependency environment. `build_report.py` reads the actual CSVs and figure files; numerical report tables are never manually transcribed. The final verification independently recomputes primary metrics and summaries. For visual review, render every report page (for example with `pdftoppm`) and inspect it after rebuilding the report.

## Fixed choices and ambiguities

Base seed 55208; Q1 run r: 56208+r; Q2 fixed split: 57208; Q2 trial r: 58208+r. Representative Q1 round 1 is prespecified. C is selected by five-fold mean accuracy from `[0.01, 0.1, 1, 10, 100]` for Q1 and `[0.01, 0.1, 1, 10]` for Q2; exact ties favor the smaller C. LinearSVC uses L1, squared-hinge and dual=False. Q1 uses tolerance 1e-4 and max_iter 200000; Q2 uses tolerance 1e-3 and max_iter 1000000. Q1 convergence warnings are errors. For Q2, a solver-limit warning requires independent L1 squared-hinge KKT verification (maximum residual <=1e-3); an unverified fit fails. Every checked case is logged in results/solver_checks, using only current acquired labels. This explicitly verifies zero-optimum stopping warnings instead of silently accepting them. Q1 MinMaxScaler and Q2 StandardScaler stay inside each SVM CV pipeline. The scaler is refitted during self-training on the current labeled/pseudo-labeled pool.

Q1 rounds take 71 B and 42 M test cases. Each self-training run starts with 143 B and 85 M labeled cases; C is tuned once and reused for 228 single-case additions. Hidden labels are not passed into self-training. K-means uses 30 random restarts and independent nearest-30 votes. Ties vote B. Its M score sums softmax(-Euclidean distance) mass over M-labeled centers, so equal class mappings naturally yield a constant score and AUC 0.5.

Spectral clustering uses MinMax features, RBF gamma=1, fit_predict, and **all training members** for class votes and M fractions. Test features are jointly clustered with training features and cluster IDs matched using shared training assignments only; training-derived labels/fractions then score test cases. This is transductive and is not an identical information setting to the other three inductive methods. Test labels never influence clustering or matching.

Preliminary Q2 MinMax-scaled paths encountered nonconvergent fits. Q2 therefore uses StandardScaler for conditioning, tol=1e-3, max_iter=1000000, and the four-value grid to control runtime. Six complete paired numerical checks are saved in results/numerical_check before the final run. These choices do not use test scores; unverified convergence warnings still fail execution. Diagnostic outputs are separate from final results.

Q2 uses a simple random fixed 900/472 split. Redraw the initial 10 if a class is missing **or occurs only once**, because every CV training fold must contain both classes. With 2-4 minority observations, explicitly distribute each shuffled class across five folds; validation folds can be single-class, while every training fold is asserted to have both classes. For larger counts use StratifiedKFold. The fold count is always five. Acquisition is without replacement; active batches of 10 are selected before reading their labels. If every remaining absolute margin is exactly equal, active learning draws 10 remaining cases uniformly using a separate generator seeded with the trial seed plus 200000. The source file groups cases by class, so row order would systematically favor one class in a flat batch. Partial ties in nonconstant margins retain stable ordering. Both methods start identically and finish with the complete unique 900-case pool. CV and fits still run at all 90 pool sizes, including 900.

The four WDBC algorithms share each split. The 50 banknote trials share one fixed test set, so acquisition variation does not represent uncertainty over independent test datasets. More detail and the complete footnote coverage are in the notebook and report.
