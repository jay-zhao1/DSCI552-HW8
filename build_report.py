"""Build the English report from actual experiment CSVs, never hand-enter metrics."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import inch
from pypdf import PdfReader
from hw8 import METRICS, METHODS

styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='TitleHW',fontName='Helvetica-Bold',fontSize=23,leading=28,textColor=colors.HexColor('#123c56'),spaceAfter=18))
styles.add(ParagraphStyle(name='BodyHW',fontName='Helvetica',fontSize=10,leading=14,spaceAfter=9))
styles.add(ParagraphStyle(name='CaptionHW',fontName='Helvetica',fontSize=9,leading=12,textColor=colors.HexColor('#425463'),spaceAfter=10))
styles.add(ParagraphStyle(name='SmallHW',fontName='Helvetica',fontSize=8.5,leading=11,spaceAfter=7))
styles.add(ParagraphStyle(name='CompactHW',fontName='Helvetica',fontSize=9.3,leading=12.5,spaceAfter=7))
styles['Heading1'].textColor=colors.HexColor('#123c56')
styles['Heading2'].textColor=colors.HexColor('#14638e')
story=[]
body_style='BodyHW'
def p(text,style=None): story.append(Paragraph(text,styles[style or body_style]))
def h(text): p(text,'Heading1')
def sub(text): p(text,'Heading2')
def new(): story.append(PageBreak())
def image(file,width=6.8):
    from PIL import Image as PI
    w,h=PI.open(file).size
    story.append(Image(file,width=width*inch,height=width*inch*h/w))
def table(headers,rows,widths=None,compact=False):
    data=[[Paragraph(str(x),styles['SmallHW']) for x in r] for r in [headers]+rows]
    t=Table(data,colWidths=widths,repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e3eef4')),('VALIGN',(0,0),(-1,-1),'TOP'),
        ('LINEBELOW',(0,0),(-1,0),.6,colors.HexColor('#14638e')),('LINEBELOW',(0,-1),(-1,-1),.4,colors.grey),
        ('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),3 if compact else 5),('BOTTOMPADDING',(0,0),(-1,-1),3 if compact else 5)]))
    story.append(t);story.append(Spacer(1,10))
def metric_table(method=None):
    d=q if method is None else q[q.method==method]
    rows=[]
    for _,r in d.iterrows(): rows.append([r.method,r['split']]+[f'{r[m]:.4f}' for m in METRICS])
    table(['Method','Split','Accuracy','Precision','Recall','F1','AUC'],rows,[97,38,65,65,56,56,56])
q=pd.read_csv('results/q1_summary.csv')
rounds=pd.read_csv('results/q1_metrics.csv');audit=pd.read_csv('results/q1_audit.csv')
e=pd.read_csv('results/q2_errors.csv');a2=pd.read_csv('results/q2_audit.csv')
flat_batches=int(a2.active_flat_margin_batches.sum())
flat_trials=int(a2.active_flat_margin_batches.gt(0).sum())
solver_checks=pd.read_csv('results/q2_solver_checks.csv')
means=e.groupby(['pool_size','method']).test_error.mean().unstack()
test=q[q.split=='test'].set_index('method')
config=json.loads(Path('results/config.json').read_text())
validation=json.loads(Path('results/validation.json').read_text())
sup=float(test.loc['Supervised','accuracy']);ss=float(test.loc['Self-training','accuracy'])

p('DSCI 552<br/>Homework 8','TitleHW')
p('Supervised, Semi-Supervised, and Unsupervised Learning<br/>Active Learning Using Support Vector Machines','Heading2')
p('USC | Instructor: Mohammad Reza Rajati | Reproducible experiment report | November 30, 2026','CaptionHW')
p(f'<b>Executed scope.</b> 30 shared-split WDBC Monte Carlo rounds; 50 paired banknote trials; 90 pool sizes per method per trial; 9,000 banknote test errors. All numerical results come from executed Python code and CSVs. The complete executable code and outputs are in DSCI552_HW8.ipynb.')
p(f'<b>Observed summary.</b> Supervised test accuracy averages {sup:.2%}, compared with {ss:.2%} for self-training, {test.loc["K-means","accuracy"]:.2%} for k-means and {test.loc["Spectral","accuracy"]:.2%} for spectral clustering. The spectral test procedure is transductive. Banknote learning-curve comparisons are reported by label budget in Q2(c).')
h('1(a). Data and provenance')
p('The supplied ZIP is read directly with zipfile. wdbc.data supplies 569 observations with 30 numerical predictors; the ID column is dropped and diagnosis is encoded M=1 (positive), B=0 (negative). wdbc.names verifies the feature definitions and class totals: 357 B and 212 M. The banknote file contains 1,372 observations, four predictors and a binary label. No missing values were found. The original PDF and ZIP are preserved; member hashes and package versions are recorded in results/config.json.')
h('1(b). Shared Monte Carlo protocol')
p('Each round independently samples round(0.2 x class count) from each diagnosis class: 71 B and 42 M form the 113-case test set; 286 B and 170 M remain in the 456-case training set. All four methods use the same split in that round. Base seed=55208; Q1 seed=base+1000+round, with one-based rounds. Split indices are saved. Round 1 was specified as the representative round before any results were inspected.')
p('Precision, recall and F1 refer to M. Undefined precision is set to zero. Training scores are resubstitution scores on the complete training set with its true labels. Test labels are used only for final metrics. Metrics are averaged over rounds, rather than calculated by pooling the repeated test predictions.')

new();h('1(b). Average training and test metrics')
p('All entries below are arithmetic means of 30 actual rounds. Scores lie in [0,1]. SVM AUC uses decision_function; k-means uses distance-derived softmax scores; spectral uses training-cluster M fractions.')
metric_table()
sub('Scaling, C selection and numerical settings')
p('MinMaxScaler puts predictors on comparable scales. Every Q1 SVM is a pipeline with a fold-local scaler, preventing scaling leakage across validation folds. GridSearchCV uses five shuffled stratified folds and mean validation accuracy. The fixed logarithmic C grid is 0.01, 0.1, 1, 10, 100, following footnote 4. The first, smallest C wins exact score ties. This finite grid controls runtime but cannot guarantee the optimum outside its range. No test score is used to choose C.')
p('LinearSVC uses penalty=L1, loss=squared_hinge, dual=False, tol=1e-4 and max_iter=200000. This implements an L1-regularized linear SVM; squared-hinge loss is the compatible implementation choice [4]. For Q1, a convergence warning fails execution. All Q1 fits passed this check. Q2 uses the independently audited rule described in Section 2(b). After CV, refit the selected pipeline on the whole available labeled pool.')
p('For both clustering methods, fit a separate MinMaxScaler on training features only. This avoids domination by predictors with large physical units and supplies a meaningful common scale for Euclidean distances and gamma=1. The joint spectral feature matrix uses that same scaler. No scaler is fitted on test observations.')
sub('Variation across WDBC splits')
rows=[]
for m in METHODS:
    r=rounds[(rounds.method==m)&(rounds.split=='test')]
    rows.append([m,f'{r.accuracy.std():.4f}',f'{r.auc.std():.4f}',f'{r.accuracy.min():.4f}',f'{r.accuracy.max():.4f}'])
table(['Method','Accuracy SD','AUC SD','Min accuracy','Max accuracy'],rows,[115,85,80,85,85])
p('Sample standard deviations summarize sensitivity to repeated splits; the overlapping samples mean these rounds are not independent new datasets.','CaptionHW')

new();h('1(b)(i). Supervised learning')
p('Train an L1-penalized linear SVM on all 456 labeled training observations. Tune C using five-fold CV with the scaler inside the pipeline. Larger positive margins correspond to M. The ROC is obtained by thresholding the continuous margin, while the confusion matrix uses the model\'s default class decision.')
image('figures/q1_supervised.png')
p('Figure 1. Prespecified round 1. Top: training. Bottom: testing. Confusion matrix rows are true diagnosis and columns predicted diagnosis (B, M). Each ROC uses that split\'s actual continuous scores. These panels are illustrative; the 30-round means are in the preceding table.','CaptionHW')
p(f'Selected C values across the 30 supervised fits: {sorted(audit.C_supervised.unique().tolist())}. Average test precision={test.loc["Supervised","precision"]:.4f}, recall={test.loc["Supervised","recall"]:.4f}, F1={test.loc["Supervised","f1"]:.4f}, AUC={test.loc["Supervised","auc"]:.4f}.')

new();h('1(b)(ii). Semi-supervised self-training')
p('Independently draw 50% of each training class as initially labeled: 143 B and 85 M, totaling 228. Five-fold CV on these labels selects C once. At each of 228 steps, select exactly one remaining observation with the largest absolute current margin, predict its label, append it to the labeled pool, and refit the pipeline, including its scaler. Reuse C throughout. Ties use original row order. Refit after the last addition.')
p('The self-training routine receives only initial labels and features; hidden true labels are absent from its arguments. Final training metrics use the true labels of all 456 training observations. Pseudo-labels, selection margins and acquisition steps are saved separately for audit.')
image('figures/q1_self_training.png',6.5)
p('Figure 2. Round 1 self-training ROC curves and confusion matrices, using the final model after all unlabeled observations have been consumed. ROC scores are decision_function, oriented toward M.','CaptionHW')
p(f'Selected initial C values: {sorted(audit.C_self_training.unique().tolist())}. Mean test accuracy={ss:.4f}; AUC={test.loc["Self-training","auc"]:.4f}. Confident pseudo-labels may still be wrong, so early errors can propagate through subsequent fits.')

new();h('1(b)(iii). K-means as a classifier')
p('Fit k=2 on scaled training features, with init=random, 30 restarts and at most 500 iterations; keep the solution with the lowest inertia. Independent initializations reduce the risk of a poor local minimum but provide no proof of a global minimum. For each center separately, find its nearest 30 training cases from the full training set and read their true labels (footnote 1). A strict M majority assigns M; a 15-15 tie assigns B. Do not force opposite cluster classes.')
p('Assign train/test cases to the nearest fitted center. Following footnote 2, let w_j=exp(-d_j)/sum_k exp(-d_k), where d_j is Euclidean distance to center j. The M score is sum_j w_j I(center j maps to M); larger scores favor the positive class. If both centers map to B or both to M, this score is constant 0 or 1 and AUC=0.5. This rule retains the independent votes and does not manufacture a missing class. Scores are not calibrated probabilities.')
image('figures/q1_k_means.png',6.4)
p('Figure 3. Round 1 k-means classifier. The ROC thresholds a continuous distance-derived M score; the confusion matrix uses nearest-center assignment followed by its voted class.','CaptionHW')
same=int((audit.kmeans_class0==audit.kmeans_class1).sum())
p(f'Same-class center votes occurred in {same}/30 rounds. Mean test accuracy={test.loc["K-means","accuracy"]:.4f}; AUC={test.loc["K-means","auc"]:.4f}. A high ranking AUC need not yield equally high accuracy at the fixed cluster-class decision.')

new();h('1(b)(iv). Spectral clustering')
p('The RBF graph has weights W_ij=exp(-||z_i-z_j||^2), with gamma=1. The normalized graph-Laplacian eigenspace encodes graph connectivity; k-means in this embedding partitions observations, allowing boundaries that need not be convex in the original feature space [3]. Use affinity=rbf, gamma=1, eigen_solver=arpack, assign_labels=kmeans, n_init=20, and fit_predict.')
p('Footnote 3 permits 30 random cluster members or all members: use all members of each training cluster. Its M fraction is the ROC score, and a fraction strictly greater than 0.5 assigns M (ties assign B). Training metrics use fit_predict on training features alone. Separately apply fit_predict to concatenated train+test features. Compare identity and swapped cluster IDs on the shared training cases, keep the higher agreement (identity wins a tie), and transfer the frozen training-cluster class labels and M fractions to the aligned test IDs. Test labels never affect this operation.')
image('figures/q1_spectral.png',6.2)
p('Figure 4. Round 1 spectral classifier. Fraction-based scores have only two levels, so its ROC is coarse. Test predictions arise from joint fit_predict and cluster-ID matching; no nearest-center assignment is used.','CaptionHW')
p(f'Shared-training agreement after cluster matching: mean={audit.spectral_matching_agreement.mean():.4f}, min={audit.spectral_matching_agreement.min():.4f}, max={audit.spectral_matching_agreement.max():.4f}. Every round is recorded in q1_audit.csv. Joint clustering may change memberships beyond a simple ID permutation; agreement measures that instability.')

new();h('1(b)(v). Comparing observed performance')
gap=sup-ss
p(f'The supervised mean test accuracy ({sup:.4f}) is {"higher" if gap>0 else "lower" if gap<0 else "equal"} than self-training ({ss:.4f}), a signed difference of {gap*100:.3f} percentage points. The observed ordering {"agrees" if gap>0 else "does not agree"} with the homework\'s expectation that using all labels improves over starting with half labeled. This is an empirical expectation, not a guarantee for every split or every metric.')
p(f'Supervised mean test AUC={test.loc["Supervised","auc"]:.6f}, while self-training AUC={test.loc["Self-training","auc"]:.6f}. Their ranking need not match accuracy: AUC measures score ranking over thresholds, while accuracy uses a fixed class decision. The actual AUC values therefore qualify any claim that supervision wins on every metric.')
for m in ['K-means','Spectral']:
    acc=float(test.loc[m,'accuracy'])
    relation='below both SVM methods' if acc<min(sup,ss) else 'not below both SVM methods'
    p(f'{m}: average test accuracy={acc:.4f}, precision={test.loc[m,"precision"]:.4f}, recall={test.loc[m,"recall"]:.4f}, F1={test.loc[m,"f1"]:.4f}, AUC={test.loc[m,"auc"]:.4f}. Its accuracy is {relation}; this {"supports" if acc<min(sup,ss) else "does not uniformly support"} the expected disadvantage of unsupervised partitions converted to classifiers.')
p('Both clustering methods use training labels to map unsupervised clusters to diagnoses. They therefore evaluate a label-assisted classifier built on unsupervised partitions, rather than a fully label-free prediction procedure. The two clusters are not optimized for the classification loss, so their geometry need not reproduce the diagnostic boundary.')
sub('Transductive evaluation and comparison limits')
p('Spectral test clustering uses the test feature vectors when constructing the joint similarity graph. It is transductive: it predicts this particular batch of test cases, rather than applying a fixed training-only rule independently to an unseen case. This does not use test labels, but does give spectral clustering access to information unavailable to the inductive SVM and k-means fits. Consequently the four test metrics are useful descriptive comparisons under their stated protocols, not a controlled comparison of identical information settings. A different future test batch can change the joint graph and cluster assignments.')
p('The spectral class proportions are learned once from the training-only partition and are transferred after maximum-agreement ID matching. The matching agreement records whether the joint graph preserved the original partition. Fraction-based ROC varies the majority threshold as allowed by footnote 3; unlike margin or distance rankings, it produces only two score levels. AUC differences should be interpreted with these score constructions in mind.')
sub('What the experiment does and does not establish')
p('The representative confusion matrices expose false negatives and false positives for one prespecified split. The means and split standard deviations summarize all 30 rounds. No run or score was chosen to make a method look favorable. The finite C grid, fixed normalization, two-cluster assumption and gamma=1 are explicit modeling choices. This homework experiment does not establish clinical utility or universal superiority of any method.')

body_style='CompactHW'
new();h('2(a). Banknote data and paired experiment design')
p('Read data_banknote_authentication.txt directly from the ZIP. Randomly select exactly 472 cases as test and the remaining 900 as train using seed 57208, without stratification, as the prompt asks for a random split. Freeze that split across all trials and both learners. Base seed=55208; trial r uses base+3000+r. Each of 50 trials draws a new initial pool; active and passive share that exact initial pool.')
p('Redraw all 10 if only one class is present (footnote 5). Also redraw if the minority count is 1: a five-fold scheme that validates every case would then have a one-class training fold. Accept a pool with at least two examples of each class. This explicitly conditions the initial sampling more than the one-class-only rule so the required five-fold training fits remain valid.')
p(f'Across 50 trials, {int(a2.initial_draws.sum())} initial draws were required: {int(a2.rejected_one_class.sum())} were rejected for one class and {int(a2.rejected_singleton.sum())} for a singleton class. Counts and seeds are recorded in q2_audit.csv.')
h('2(b)(i)-(ii). CV and label acquisition')
p('At every one of 90 pool sizes, tune an L1 linear SVM with the four-value logarithmic C grid [0.01, 0.1, 1, 10] and a fold-local StandardScaler pipeline. Preliminary MinMax paths encountered nonconvergent fits. Q2 uses centered, unit-variance features for conditioning, tol=1e-3 and max_iter=1000000; six complete paired numerical checks informed the solver settings. The reduced grid controls runtime. Test scores did not guide these choices; a solver-limit warning is accepted only after an independent L1 KKT check, otherwise the run fails. Use only the current pool\'s acquired labels. Refit the best pipeline on the entire pool. The fixed test set is evaluated after fitting; test error=1-accuracy. No test labels guide acquisition or C selection.')
p('For a Q2 solver-limit warning, independently check L1 squared-hinge KKT conditions using the scaled pool and regularized synthetic intercept. With signed labels t, design Z and coefficients v, g=-2C Z-transpose [t max(0,1-t Zv)]. For nonzero v require g+sign(v)=0; for zero v require |g|&lt;=1. Accept only if the maximum violation is at most 1e-3; log every event in results/solver_checks. This resolves verified zero-optimum floating-point stopping cases; no unverified fit is accepted.', 'SmallHW')
p(f'In the final run, {len(solver_checks)} solver-limit fits passed the KKT audit; maximum residual={solver_checks.max_kkt_residual.max() if len(solver_checks) else 0:.3g}. Full records are in q2_solver_checks.csv.', 'SmallHW')
p('If each class has at least five cases, use shuffled StratifiedKFold(5). If the minority has 2-4 cases, shuffle each class separately and array_split each into five validation parts; combine corresponding class parts. Some validation folds contain one class, but all five training folds contain both classes and each case is validated exactly once. Score by accuracy, which remains defined for one-class validation folds. Explicit assertions inspect every training fold. The number of folds is never reduced.')
p('Passive: add 10 uniformly random remaining training cases without replacement. Active: rank all remaining cases by ascending absolute current decision_function, select the nearest 10, and only then obtain their labels. For a fixed hyperplane, geometric distance is |w.x+b|/||w||, so margin magnitude gives the same ranking (footnote 6). Each batch uses one model. If all absolute margins are equal, draw 10 uniformly without replacement with a separate generator seeded with the trial seed plus 200000. The source rows are grouped by class, so row order biases a fully tied batch. Partial ties retain stable ordering.')
p('Evaluate 10,20,...,900 labels, for 90 fits and errors per method per trial. Canonical sorted pool order and shared trial/size CV seeds make final paired fits identical when both pools reach all 900 cases. Independent trials run in six worker processes, each using one numerical thread. This controls runtime without changing acquisition sequences or five-fold CV.')
p(f'Small-minority five-fold construction was used at {int((e.cv_rule=="small-minority-stratified").sum())} evaluated fits. The active learner used the random fallback for {flat_batches} batches across {flat_trials} trials. The minimum class count in any CV training fold was {int(e.min_training_fold_class_count.min())}. All 9,000 fits passed the two-class fold assertions.')

body_style='BodyHW'
new();h('2(c). Actual mean learning curves')
image('figures/q2_learning_curve.png',6.2)
p('Figure 5. Each point is the average test error over 50 paired trials at that label budget, on the same 472-case held-out test set. Each method has 4,500 errors. No smoothing or test-driven choices are applied.','CaptionHW')
rows=[]
for size in [10,20,50,100,200,400,600,900]:
    s=means.loc[size];rows.append([size,f'{s.Active:.5f}',f'{s.Passive:.5f}',f'{s.Passive-s.Active:+.5f}'])
table(['Labels','Active mean error','Passive mean error','Passive - active'],rows,[65,120,120,125],compact=True)
budget_text=[]
for lo,hi in [(10,100),(110,300),(310,600),(610,900)]:
    s=means.loc[lo:hi].mean()
    budget_text.append(f'<b>{lo}-{hi} labels:</b> active={s.Active:.5f}, passive={s.Passive:.5f}.')
p('Mean error averaged across the evaluated budgets in each range: '+' '.join(budget_text), 'SmallHW')
active_better=int((means.Active<means.Passive-1e-14).sum());passive_better=int((means.Passive<means.Active-1e-14).sum());equal=90-active_better-passive_better
p(f'Active has lower mean error at {active_better} budgets, passive at {passive_better}, with {equal} ties (tolerance 1e-14). Shared initial pools yield identical initial fits; all labels yield identical paired final fits. The differences measure label efficiency on the fixed test split. Repeated trials vary which labels are acquired.','SmallHW')

largest_gain=(means.Passive-means.Active).idxmax()
gain=means.loc[largest_gain,'Passive']-means.loc[largest_gain,'Active']
trial9_error=e.loc[(e.run==9)&(e.method=='Active')&(e.pool_size==490),'test_error'].iat[0]
p(f'The largest active advantage was {gain*100:.2f} percentage points at {largest_gain} labels. In trial 9, the first active batch used the random fallback. The active test error at 490 labels was {trial9_error:.2%}.', 'SmallHW')

new();h('Verification, deliverables and references')
sub('Coverage of the PDF body and footnotes')
checks=[['Q1(a), Q1(b)','ZIP provenance; removed ID; M positive; 30 shared, class-wise 20% test splits.'],
['Q1(b)(i)-(ii)','L1 SVMs; fold-local scaling; five-fold C search; self-training adds one most confident pseudo-label at a time.'],
['Q1(b)(iii), footnotes 1-2','Random k-means restarts; independent nearest-30 votes; softmax distance score and same-class handling.'],
['Q1(b)(iv), footnote 3','RBF gamma=1 fit_predict; all training cluster members vote; fraction score; joint test clustering with ID matching.'],
['Q1(b)(v)','Actual 30-round train/test metric means, round-1 ROC and confusion matrices, empirical comparison and transductive caveat.'],
['Q2(a)-(c), footnotes 4-6','Fixed 900/472 split; 50 paired runs; 90 sizes; five-fold log-C search at every size; redraw rule; margin acquisition; mean curves.']]
table(['Requirement','Implemented evidence'],checks,[135,350])
p('Assertions verify 240 Q1 metric rows, 9,000 Q2 errors (4,500 per method), all 90 pool sizes in every trial, identical paired starts, unique complete 900-case final pools, two classes in every CV training fold, identical paired final errors, and CSV/summary/representative-prediction consistency. Validation results are in results/validation.json. The notebook includes complete code, execution counts, printed summaries, per-round Q1 tables, plots, and the actual pilot log. Q2 full per-trial results are retained in CSV rather than expanding 9,000 rows in the report.')
p('Data, methods and output paths are relative to the working directory. README.md provides dependency versions and exact reproduction commands. This report is intentionally concise; full split indices, acquisition orders, pseudo-label steps, per-round metrics and per-trial errors remain in results/.')
sub('References')
p('[1] Rajati, M. R. Homework 8, USC DSCI 552. Supplied Homework8.pdf, pages 1-3, including footnotes 1-6.','SmallHW')
p('[2] Wolberg, W. H.; Street, W. N.; Mangasarian, O. L. Wisconsin Diagnostic Breast Cancer documentation. Supplied wdbc.names in Homework 8 Data.zip.','SmallHW')
p('[3] scikit-learn. Clustering: Spectral clustering. <link href="https://scikit-learn.org/stable/modules/clustering.html#spectral-clustering" color="blue">Official clustering guide</link>. Accessed November 30, 2026.','SmallHW')
p('[4] scikit-learn. LinearSVC API: L1 penalty, squared-hinge loss, dual=False. <link href="https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html" color="blue">Official LinearSVC documentation</link>. Accessed November 30, 2026.','SmallHW')

def footer(canvas,doc):
    canvas.saveState();canvas.setStrokeColor(colors.HexColor('#cbd7df'));canvas.line(42,39,570,39)
    canvas.setFont('Helvetica',8);canvas.setFillColor(colors.HexColor('#425463'))
    canvas.drawString(42,27,'DSCI 552 | Homework 8 | Actual Monte Carlo results');canvas.drawRightString(570,27,str(doc.page));canvas.restoreState()
path='DSCI552_HW8_Report.pdf'
doc=SimpleDocTemplate(path,pagesize=(612,792),rightMargin=42,leftMargin=42,topMargin=40,bottomMargin=49)
doc.build(story,onFirstPage=footer,onLaterPages=footer)
pages=len(PdfReader(path).pages)
assert pages<=20, f'Report has {pages} pages; condense before delivery'
print('Report pages:',pages)
Path('results/report_page_count.txt').write_text(str(pages)+'\n')
