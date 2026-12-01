from pathlib import Path
import nbformat as nbf
nb=nbf.v4.new_notebook(); cells=[]
def md(s): cells.append(nbf.v4.new_markdown_cell(s))
def code(s): cells.append(nbf.v4.new_code_cell(s))
md('''# DSCI 552 - Homework 8
Complete Monte Carlo experiments, generated from the supplied ZIP. All methods, captions, and conclusions are in English. The source PDF and ZIP remain unchanged.

## Reproducibility and implementation decisions
Base seed: **55208**. Q1 run seed = base + 1000 + run; Q2 split seed = base + 2000; Q2 trial seed = base + 3000 + run. Representative Q1 run: **1**, fixed before execution. All row identifiers in CSVs are zero-based. Relative paths are resolved from this notebook's directory.

The fixed, logarithmic C grid is `[0.01, 0.1, 1, 10, 100]` for Q1 and `[0.01, 0.1, 1, 10]` for Q2. Preliminary Q2 paths with MinMax scaling encountered nonconvergent fits. Q2 therefore uses StandardScaler, tol=1e-3, max_iter=1000000 and the reduced grid for conditioning and runtime. Six complete paired numerical checks informed the solver settings. Every final fit is still checked for convergence or independently verified L1 KKT optimality. This affordable grid follows the logarithmic-search guidance in footnote 4; it is a finite search, not a guarantee of a globally optimal C. All searches retain five folds. Selection maximizes mean validation accuracy; exact ties select the first (smallest) C. LinearSVC uses an L1 penalty, squared-hinge loss and dual=False. Q1 uses tolerance 1e-4 and at most 200,000 iterations; Q2 uses tolerance 1e-3 and at most 1,000,000 iterations. Q1 convergence warnings are errors. For Q2 only, a solver-limit warning is accepted if an independent L1 squared-hinge KKT residual is at most 1e-3; otherwise it is an error. With signed labels t, augmented scaled design Z (including the regularized intercept), and coefficients v, compute g=-2*C*Z.T@(t*max(0,1-t*(Z@v))). Active coefficients require g+sign(v)=0; zero coefficients require |g|<=1. The largest violation is checked and every such event is logged under results/solver_checks. This handles zero-optimum floating-point stopping warnings without accepting unverified fits. Q1 uses MinMaxScaler and Q2 uses StandardScaler inside the SVM CV pipeline, so each fold fits its scaler using only its training portion. Standard scaling centers the banknote predictors and improves conditioning in small acquired pools. Refit uses the complete current labeled pool. Scaling is not clipped on unseen observations.

## 1(a). Data and provenance
Read `wdbc.data`, `wdbc.names`, and `data_banknote_authentication.txt` directly from `Homework 8 Data.zip`; no substitute dataset or download is used. WDBC contains 569 cases, 30 real-valued predictors, 357 B and 212 M. Drop the ID; M=1, B=0. Feature descriptions are verified against wdbc.names. Neither data table has missing values.
''')
# Embed complete implementation, not merely an import.
code(Path('hw8.py').read_text())
code('''import sys, platform, sklearn, scipy, nbformat, nbclient, reportlab
from IPython.display import display, Image
versions = {'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,
            'scikit-learn':sklearn.__version__,'scipy':scipy.__version__,'matplotlib':matplotlib.__version__,
            'nbformat':nbformat.__version__,'nbclient':nbclient.__version__,'reportlab':reportlab.Version}
X_wdbc,y_wdbc,X_bank,y_bank,hashes=load_data()
print(versions)
print('WDBC:',X_wdbc.shape, np.bincount(y_wdbc),'Banknote:',X_bank.shape,np.bincount(y_bank))
print('ZIP member SHA256:',hashes)
Path('results/config.json').write_text(json.dumps(dict(seed=SEED,C_grid=C_GRID.tolist(),q2_C_grid=Q2_C_GRID.tolist(),representative_run=REP_RUN,
    q1_runs=30,q2_trials=50,q1_scaler="MinMaxScaler",q2_scaler="StandardScaler",q1_tol=1e-4,q2_tol=1e-3,q1_max_iter=200000,q2_max_iter=1000000,q2_pool_sizes=list(range(10,901,10)),versions=versions,member_sha256=hashes),indent=2))
''')
md('''## Small-scale pilot (before the complete experiments)
One Q1 split runs all four methods and the complete one-point-at-a-time self-training loop. Two paired Q2 trials run pool sizes 10, 20, and 30 with full five-fold CV. Pilot outputs are isolated under results/pilot and excluded from final averages. The pilot was executed using `python run_pilot.py`; its actual log follows.''')
code("print(Path('results/pilot.log').read_text())")
md('''## 1(b)(i). Supervised learning
For each of 30 Monte Carlo rounds, sample approximately 20% independently within each class (round to nearest integer): 71 B and 42 M test cases, leaving 456 training cases. All four methods share those exact indices. The pipeline tunes C on the training data only. Train metrics are resubstitution metrics, not out-of-fold estimates. ROC/AUC use the continuous decision_function, oriented toward M.

## 1(b)(ii). Semi-supervised self-training
Select round(50% of each training class) as labeled: 143 B and 85 M, 228 total. Tune C once using five-fold CV on those labels, then reuse it. At each step choose exactly one remaining sample with largest absolute decision_function, predict its label, append it, and refit the pipeline (including scaler) on the updated labeled/pseudo-labeled pool. The selection function never receives hidden true labels. Ties use original row order. Refit after the final addition. Final train metrics use the true labels of all 456 training cases; test labels are reserved for evaluation.

## 1(b)(iii). K-means classification
Use MinMax features fitted on training only, k=2, random initialization, 30 restarts, and the smallest inertia solution. Restarts reduce initialization sensitivity and the risk of poor local minima; they cannot prove global optimality. Independently for each center, select the nearest 30 training observations from the entire training set (not restricted to cluster membership), as the question states. A strict majority of M assigns M, otherwise B; a 15-15 tie assigns B. Both clusters may receive the same class and are never forced into opposite classes.

Assign test cases to their nearest center. Following footnote 2, convert negative Euclidean distances to softmax weights w_j(x)=exp(-d_j)/sum_k exp(-d_k). The positive score is sum_j w_j(x) * I(center j is labeled M). Thus larger scores favor M. If both centers vote B (M), the score is constantly 0 (1), giving AUC 0.5 without inventing a positive (negative) cluster. These are distance-derived scores, not calibrated disease probabilities.

## 1(b)(iv). Spectral clustering
Build the RBF similarity graph W_ij=exp(-gamma * ||z_i-z_j||^2), gamma=1. A normalized graph-Laplacian eigenspace represents graph connectivity, and k-means in that embedding produces two clusters, allowing non-convex boundaries in the original space. Use SpectralClustering(affinity='rbf', gamma=1, eigen_solver='arpack', assign_labels='kmeans', n_init=20) and fit_predict. Source: [scikit-learn clustering guide](https://scikit-learn.org/stable/modules/clustering.html#spectral-clustering).

Footnote 3 permits either 30 random members or all members: use **all training members** in each training cluster. Its M fraction supplies the ROC score; a strict fraction >0.5 assigns M, with ties assigning B. Training predictions come only from fit_predict on the training set. Separately run fit_predict on concatenated train+test features, transformed with the training-only scaler. Match the two joint cluster IDs to training cluster IDs by the permutation maximizing agreement on the shared training observations (identity wins exact ties). Apply the frozen training-cluster class labels and M fractions to the aligned test cluster IDs; no test labels participate in matching, mapping, or scores. Save agreement each round.

This is **transductive evaluation**: test features help form the joint graph, while other methods predict from a training-only fit. It is not a strictly equivalent inductive comparison. Cluster labels also use training labels for both clustering methods, so these are unsupervised partitions converted into classifiers, not fully label-free classifiers. Never assign spectral test cases by center distance.
''')
code('''# The full experiment: 30 new Monte Carlo rounds, not pilot reuse.
q1_summary=q1(30)
display(q1_summary.round(6))
display(pd.read_csv('results/q1_audit.csv'))
''')
md('''## 1(b)(i)-(iv). Representative ROC curves and confusion matrices
Round 1 was fixed in advance. Each panel reports training and test ROC/AUC and confusion matrices with B=0 and M=1; rows are truth, columns prediction. No favorable round was selected after the experiment.''')
code('''make_figures(q1_only=True)
for method in METHODS:
    display(Image(filename=f'figures/q1_{method.lower().replace("-","_")}.png'))
''')
md('''## 1(b)(v). Comparison of observed results''')
code('''test_q1=q1_summary.xs('test',level='split')
best=test_q1.accuracy.idxmax()
print(f'Highest mean test accuracy: {best} ({test_q1.loc[best,"accuracy"]:.4%}).')
print(f'Supervised minus self-training accuracy: {test_q1.loc["Supervised","accuracy"]-test_q1.loc["Self-training","accuracy"]:.4%}.')
print('The supervised/semi-supervised expectation is assessed using this actual signed difference; it is an expectation, not a theorem.')
print('Compare each clustering method against both SVMs in the table. Spectral uses test features transductively; both cluster classifiers also use training labels for mapping.')
audit=pd.read_csv('results/q1_audit.csv')
print('Spectral shared-training agreement: mean/min/max',audit.spectral_matching_agreement.agg(['mean','min','max']).to_dict())
print('K-means same-class rounds:',int((audit.kmeans_class0==audit.kmeans_class1).sum()))
''')
md('''## 2(a). Banknote data and fixed split
One simple random split gives exactly 900 training and 472 test observations. Keep it fixed for 50 paired trials. The two methods share a fresh randomly drawn initial pool of 10 in each trial. Redraw all 10 if only one class is present (footnote 5); additionally redraw if either class has only one case, because one fold would otherwise lose that class from its training portion. Record all attempts and rejection counts.

## 2(b)(i)-(ii). Passive and active acquisition with five-fold CV
Tune C separately at every pool size from Q2_C_GRID=[0.01,0.1,1,10] using only labels already acquired. StandardScaler is fitted within each CV fold; centering and unit-variance scaling improve numerical conditioning. Q2 uses tol=1e-3 and max_iter=1000000, fixed before the final run. With at least five members per class, use shuffled StratifiedKFold(5). With 2-4 minority members, distribute each shuffled class across five folds using array_split. Some validation folds then contain one class, which is valid for accuracy; **every training fold must contain both classes**, checked explicitly. Each observation is validated once; the five accuracy scores receive equal weight. We do not reduce the number of folds.

Passive learning samples 10 remaining observations uniformly without replacement. Active learning ranks remaining features by ascending absolute current decision_function (distance to a fixed linear hyperplane is proportional to that magnitude), chooses the first 10, and then obtains their labels for the next fit. All ten queries are a batch chosen by the same current model. If all remaining absolute margins are exactly equal, select 10 uniformly without replacement using a separate generator seeded with the trial seed + 200000. This avoids a source-row preference when the model gives every candidate the same score. With nonconstant margins, retain the stable ordering for partial ties. Both decisions use scores and indices alone. The Q2 audit records the tie seed and number of random batches. The 90 evaluated sizes are 10,20,...,900. All tests use the same held-out 472 cases; error=1-accuracy. Canonical sorted pool order and a trial/size-specific CV seed shared by both methods ensure identical fits when the final pools coincide. Six independent trial worker processes control runtime; each model search itself uses one process and one numerical thread.
''')
code('''q2_summary=q2(50,900,workers=6)
display(q2_summary)
display(pd.read_csv('results/q2_audit.csv'))
''')
md('''## 2(c). Mean learning curves and conclusions
Each plotted point averages 50 test errors at the same pool size. The fixed test set makes repeated comparisons paired but does not create 50 independent test datasets. The curve is descriptive, with no test-driven retuning.''')
code('''make_figures(q2_only=True)
display(Image(filename='figures/q2_learning_curve.png'))
e=pd.read_csv('results/q2_errors.csv')
means=e.groupby(['pool_size','method']).test_error.mean().unstack()
display(means.loc[[10,20,50,100,200,400,600,900]].round(6))
print('Pool sizes where active has lower / equal / higher mean error:',
      int((means.Active<means.Passive-1e-14).sum()),int(np.isclose(means.Active,means.Passive,rtol=0,atol=1e-14).sum()),int((means.Active>means.Passive+1e-14).sum()))
for lo,hi in [(10,100),(110,300),(310,600),(610,900)]:
    s=means.loc[lo:hi].mean()
    print(f'{lo}-{hi} labels: active={s.Active:.6f}, passive={s.Passive:.6f}, passive-active={s.Passive-s.Active:.6f}')
print('The paired methods start with the same information and converge to the same full training pool. See the measured ranges above for label-budget efficiency.')
''')
md('''## Verification against the PDF body and all footnotes
Footnote 1: training labels assign classes to the k-means centers via 30-case votes. Footnote 2: ROC scores use softmax of negative center distances. Footnote 3: spectral uses all training cluster members for voting and fraction-based ROC. Footnote 4: finite logarithmic C grid with five-fold CV. Footnote 5: redraw a one-class initial pool, with an additional singleton exclusion required for valid two-class training folds. Footnote 6: rank linear hyperplane proximity by absolute margin.

The following asserts the run counts, 50x90 errors per method, all pool sizes, unique complete final pools, shared starts, identical final paired errors, nonmissing metrics, representative confusion/ROC source consistency, and CSV summary consistency. Complete per-round metrics and per-trial error tables are retained in CSV; acquisition orders and split indices support auditing.
''')
code('''validation=validate()
print(json.dumps(validation,indent=2))
print('Q1 complete per-round metrics:')
with pd.option_context('display.max_rows',240): display(pd.read_csv('results/q1_metrics.csv'))
print('Q2 per-trial errors are fully preserved in results/q2_errors.csv (9,000 rows); summary is above.')
''')
md('''## References
1. Homework8.pdf, USC DSCI 552, Mohammad Reza Rajati, pp. 1-3 and footnotes 1-6 (supplied).
2. wdbc.names, Wisconsin Diagnostic Breast Cancer dataset documentation (supplied inside ZIP).
3. [scikit-learn: Spectral clustering and similarity graphs](https://scikit-learn.org/stable/modules/clustering.html#spectral-clustering), accessed 2026-11-30.
4. [scikit-learn: LinearSVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html), accessed 2026-11-30. L1 uses squared-hinge loss with dual=False.
''')
nb['cells']=cells
nb.metadata={'kernelspec':{'display_name':'Python 3 (HW8)','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.12'}}
nbf.write(nb,'DSCI552_HW8.ipynb')
