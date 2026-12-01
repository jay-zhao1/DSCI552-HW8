"""Independent delivery audit, including PDF count and notebook completeness."""
from pathlib import Path
import json, hashlib, zipfile
import numpy as np
import pandas as pd
import nbformat
from pypdf import PdfReader
import hw8
checks=hw8.validate()
nb=nbformat.read('DSCI552_HW8.ipynb',as_version=4)
code=[c for c in nb.cells if c.cell_type=='code']
assert code[0].source == Path('hw8.py').read_text()
assert all(c.execution_count is not None for c in code)
assert not any(o.output_type=='error' for c in code for o in c.outputs)
assert sum('image/png' in o.get('data',{}) for c in code for o in c.outputs)==5
assert [c.execution_count for c in code]==list(range(1,len(code)+1))
stdout='\n'.join(o.get('text','') for c in code for o in c.outputs)
assert 'Q1 run 30/30' in stdout and 'Q2 completed 50/50' in stdout
reader=PdfReader('DSCI552_HW8_Report.pdf'); assert len(reader.pages)<=20
pdf='\n'.join(p.extract_text() for p in reader.pages)
for _,r in pd.read_csv('results/q1_summary.csv').iterrows():
    for col in hw8.METRICS: assert f'{r[col]:.4f}' in pdf,(col,r[col])
e=pd.read_csv('results/q2_errors.csv')
m=e.groupby(['pool_size','method']).test_error.mean().unstack()
initial_errors=e[e.pool_size==10].pivot(index='run',columns='method',values='test_error')
assert np.array_equal(initial_errors.Active,initial_errors.Passive)
for size in [10,20,50,100,200,400,600,900]:
    for method in ['Active','Passive']: assert f'{m.loc[size,method]:.5f}' in pdf
splits=pd.read_csv('results/q1_splits.csv');X,y,_,_,_=hw8.load_data()
for run,g in splits.groupby('run'):
    tr=g[g.split=='train'].row.to_numpy();te=g[g.split=='test'].row.to_numpy()
    assert len(tr)==456 and len(te)==113 and not set(tr)&set(te)
    assert np.bincount(y[te]).tolist()==[71,42]
    assert np.array_equal(np.sort(np.r_[tr,te]),np.arange(569))
pseudo=pd.read_csv('results/q1_pseudo_labels.csv')
assert len(pseudo)==30*228
for run,g in pseudo.groupby('run'):
    assert len(g)==228 and g.training_row.nunique()==228
    train=splits[(splits.run==run)&(splits.split=='train')].row.to_numpy()
    initial=np.setdiff1d(np.arange(456),g.training_row.to_numpy())
    assert np.bincount(y[train[initial]],minlength=2).tolist()==[143,85]
orders=pd.read_csv('results/q2_acquisition_order.csv')
Xb,yb,tr,te=hw8.banknote_split()
q2_audit=pd.read_csv('results/q2_audit.csv').set_index('run')
assert (q2_audit.active_tie_seed==q2_audit.seed+200000).all()
assert q2_audit.active_flat_margin_batches.ge(0).all()
trial=9
active_order=orders[(orders.run==trial)&(orders.method=='Active')].sort_values('acquisition_rank').training_row.to_numpy()
initial=np.sort(active_order[:10])
remaining=np.setdiff1d(np.arange(900),initial)
seed=int(q2_audit.loc[trial,'seed'])
model,*_=hw8.tune(Xb[tr[initial]],yb[tr[initial]],seed+10,grid=hw8.Q2_C_GRID,q2_mode=True)
margins=np.abs(model.decision_function(Xb[tr[remaining]]))
assert np.all(margins==margins[0])
expected=np.random.default_rng(seed+200000).choice(remaining,10,replace=False)
assert np.array_equal(active_order[10:20],expected)
assert q2_audit.loc[trial,'active_flat_margin_batches']>=1
checks['q2_trial_9_first_flat_batch_matches_seeded_draw']=True
assert len(tr)==900 and len(te)==472 and not set(tr)&set(te)
for (run,method),g in orders.groupby(['run','method']):
    rows=g.sort_values('acquisition_rank').training_row.to_numpy(); assert np.bincount(yb[tr[rows[:10]]],minlength=2).min()>=2
    # Reconstruct all five-fold class-count checks from actual acquired pools.
    for size in range(10,901,10):
        yy=yb[tr[np.sort(rows[:size])]]
        folds,rule,minimum=hw8.five_folds(yy,hw8.SEED+3000+run+size)
        recorded=e[(e.run==run)&(e.method==method)&(e.pool_size==size)].iloc[0]
        assert minimum==recorded.min_training_fold_class_count and rule==recorded.cv_rule
events=[]
for file in Path('results/solver_checks').glob('*.jsonl'):
    events.extend(json.loads(line) for line in file.read_text().splitlines())
assert all(event['accepted'] and event['max_kkt_residual']<=1e-3 for event in events)
checks['q2_solver_limit_fits_kkt_verified']=len(events)
checks['q2_max_verified_kkt_residual']=max([event['max_kkt_residual'] for event in events],default=0)
original=json.loads(Path('results/original_sha256.json').read_text())
assert all(hashlib.sha256(Path(n).read_bytes()).hexdigest()==h for n,h in original.items())
with zipfile.ZipFile('Homework 8 Data.zip') as z:
    assert all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in json.loads(Path('results/config.json').read_text())['member_sha256'].items())
checks.update(report_pages=len(reader.pages),executed_code_cells=len(code),no_notebook_errors=True,
              notebook_run_logs_complete=True,pdf_primary_numbers_match_csv=True,all_folds_independently_reconstructed=True,
              original_files_hash_verified=True,q1_classwise_splits_verified=True)
Path('results/final_verification.json').write_text(json.dumps(checks,indent=2))
print(json.dumps(checks,indent=2))
