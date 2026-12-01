from pathlib import Path
import json, hashlib
import pandas as pd
import nbformat
import importlib.metadata as metadata
nb=nbformat.read('DSCI552_HW8.ipynb',as_version=4)
for cell in nb.cells:
    if cell.cell_type=='markdown':
        cell.source=cell.source.replace('A preliminary Q2 C=100 fit failed to converge, so Q2 excludes that value for numerical stability and runtime; this was decided before the final 50 trials.', 'A preliminary wider-grid Q2 acquisition path encountered a nonconvergent C=0.01 fit. The reduced Q2 grid changes the acquisition path and controls runtime; it passed a full 180-model path check before the final 50 trials. Every final fit is still checked for convergence.')
q=pd.read_csv('results/q1_summary.csv'); t=q[q.split=='test'].set_index('method')
e=pd.read_csv('results/q2_summary.csv'); m=e.pivot(index='pool_size',columns='method',values='mean')
a=pd.read_csv('results/q1_audit.csv')
gap=t.loc['Supervised','accuracy']-t.loc['Self-training','accuracy']
text=f'''## Final data-derived synthesis

Supervised mean test accuracy was **{t.loc['Supervised','accuracy']:.4f}**, self-training **{t.loc['Self-training','accuracy']:.4f}**, k-means **{t.loc['K-means','accuracy']:.4f}**, and spectral **{t.loc['Spectral','accuracy']:.4f}**. The supervised-minus-self-training difference was **{gap*100:.3f} percentage points**, which {'supports' if gap>0 else 'does not support'} the anticipated supervised advantage in average accuracy. '''
text+=f"Supervised test AUC was {t.loc['Supervised','auc']:.6f}, compared with {t.loc['Self-training','auc']:.6f} for self-training, so the accuracy ordering does not imply superiority on every metric. "
for method in ['K-means','Spectral']:
    below=t.loc[method,'accuracy']<min(t.loc['Supervised','accuracy'],t.loc['Self-training','accuracy'])
    text+=f"{method} {'fell below both SVMs' if below else 'did not fall below both SVMs'} in mean test accuracy. "
text+=f'''These conclusions are specific to this grid, scaling, and dataset. Spectral test evaluation uses the test features transductively and should not be interpreted as an identical inductive comparison. Its shared-training matching agreement averaged {a.spectral_matching_agreement.mean():.4f} (minimum {a.spectral_matching_agreement.min():.4f}).

'''
for lo,hi in [(10,100),(110,300),(310,600),(610,900)]:
    s=m.loc[lo:hi].mean()
    text+=f"At **{lo}-{hi} labels**, active mean test error averaged **{s.Active:.5f}**, versus passive **{s.Passive:.5f}** across those budgets; {'active' if s.Active<s.Passive else 'passive' if s.Passive<s.Active else 'neither'} was more effective in this range. "
gap_by_size=m.Passive-m.Active
active_wins=int((gap_by_size>1e-14).sum())
passive_wins=int((gap_by_size< -1e-14).sum())
text+=f"Active had lower mean error at **{active_wins}/90** budgets, passive at **{passive_wins}/90**, and {90-active_wins-passive_wins} tied. "
events=[]
for file in Path('results/solver_checks').glob('*.jsonl'):
    events.extend(json.loads(line) for line in file.read_text().splitlines())
pd.DataFrame(events,columns=['seed','C','n','max_kkt_residual','nonzero','accepted']).to_csv('results/q2_solver_checks.csv',index=False)
text+=f"Q2 had {len(events)} solver-limit fits accepted after independent KKT verification; the maximum residual was {max([x['max_kkt_residual'] for x in events],default=0):.3g}. "
text+='The paired curves agree at their identical initial pools and complete final pools. This is label-budget efficiency on one fixed test split, not evidence of universal superiority.\n'
nb.cells=[c for c in nb.cells if not(c.cell_type=='markdown' and c.source.startswith('## Final data-derived synthesis'))]
nb.cells.append(nbformat.v4.new_markdown_cell(text))
nbformat.write(nb,'DSCI552_HW8.ipynb')
Path('results/environment.json').write_text(json.dumps({p:metadata.version(p) for p in ['numpy','pandas','scikit-learn','scipy','matplotlib','nbformat','nbclient','ipykernel','reportlab','pypdf','Pillow']},indent=2))
Path('results/original_sha256.json').write_text(json.dumps({n:hashlib.sha256(Path(n).read_bytes()).hexdigest() for n in ['Homework8.pdf','Homework 8 Data.zip']},indent=2))
print(text)
