"""Reproducible DSCI 552 HW8 experiments. All paths are relative to cwd."""
from pathlib import Path
from io import BytesIO
import os, json, hashlib, zipfile, time, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, confusion_matrix
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.exceptions import ConvergenceWarning
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from concurrent.futures import ProcessPoolExecutor, as_completed

SEED = 55208
C_GRID = np.logspace(-2, 2, 5)
Q2_C_GRID = np.logspace(-2, 1, 4)  # Runtime/numerical choice, fixed before final Q2 runs.
REP_RUN = 1  # Fixed before inspecting results, one-based.
METRICS = ['accuracy', 'precision', 'recall', 'f1', 'auc']
METHODS = ['Supervised', 'Self-training', 'K-means', 'Spectral']
for d in ['results', 'figures']: Path(d).mkdir(exist_ok=True)
# Numerical convergence warnings are errors: a run cannot silently accept them.
warnings.filterwarnings('error', category=ConvergenceWarning)

def load_data():
    with zipfile.ZipFile('Homework 8 Data.zip') as z:
        names = z.read('wdbc.names').decode()
        assert '357 benign, 212 malignant' in names
        w = pd.read_csv(BytesIO(z.read('wdbc.data')), header=None)
        b = pd.read_csv(BytesIO(z.read('data_banknote_authentication.txt')), header=None)
        hashes = {n: hashlib.sha256(z.read(n)).hexdigest() for n in ['wdbc.data','wdbc.names','data_banknote_authentication.txt']}
    assert w.shape == (569,32) and b.shape == (1372,5)
    assert not w.isna().any().any() and not b.isna().any().any()
    X, y = w.iloc[:,2:].to_numpy(float), (w[1] == 'M').to_numpy(int)
    return X,y,b.iloc[:,:4].to_numpy(float),b[4].to_numpy(int),hashes

class AuditedLinearSVC(LinearSVC):
    """Accept a solver-limit warning only if an independent L1 KKT check passes."""
    def fit(self, X, y, sample_weight=None):
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter('always', ConvergenceWarning)
            super().fit(X,y,sample_weight=sample_weight)
        convergence=[w for w in captured if issubclass(w.category,ConvergenceWarning)]
        for w in captured:
            if not issubclass(w.category,ConvergenceWarning): warnings.warn(w.message,w.category)
        if convergence:
            assert sample_weight is None and self.class_weight is None and self.loss=='squared_hinge' and self.penalty=='l1'
            signs=2*np.asarray(y)-1
            Z=np.column_stack([X,np.full(len(X),self.intercept_scaling)])
            coef=np.r_[self.coef_.ravel(),self.intercept_[0]/self.intercept_scaling]
            gradient=-2*self.C*Z.T@(signs*np.maximum(0,1-signs*(Z@coef)))
            residual=np.where(coef!=0,np.abs(gradient+np.sign(coef)),np.maximum(np.abs(gradient)-1,0))
            kkt=float(np.max(residual))
            event=dict(seed=int(self.random_state),C=float(self.C),n=len(y),max_kkt_residual=kkt,
                       nonzero=int(np.count_nonzero(coef)),accepted=bool(kkt<=1e-3))
            folder=Path(os.environ.get('HW8_SOLVER_LOG_DIR','results/solver_checks'));folder.mkdir(parents=True,exist_ok=True)
            with (folder/f'{int(self.random_state)}.jsonl').open('a') as f: f.write(json.dumps(event)+'\n')
            if kkt>1e-3: raise ConvergenceWarning(f'Unverified solver-limit fit: KKT residual={kkt}')
            self.kkt_verified_=kkt
        return self

def svm(seed, C=1, q2_mode=False):
    return Pipeline([('scale', StandardScaler() if q2_mode else MinMaxScaler()), ('svm', (AuditedLinearSVC if q2_mode else LinearSVC)(penalty='l1', loss='squared_hinge', dual=False,
                      C=C, tol=1e-3 if q2_mode else 1e-4, max_iter=1000000 if q2_mode else 200000, random_state=int(seed)))])

def five_folds(y, seed):
    """Five validation folds; assert every training fold contains both classes."""
    counts = np.bincount(y, minlength=2)
    assert counts.min() >= 2
    if counts.min() >= 5:
        splits = list(StratifiedKFold(5, shuffle=True, random_state=int(seed)).split(np.zeros(len(y)), y))
        rule = 'stratified'
    else:
        # Explicit stratification without sklearn's minority-count warning.
        rng = np.random.default_rng(seed)
        parts = [np.array_split(rng.permutation(np.flatnonzero(y == c)), 5) for c in [0,1]]
        splits = []
        for k in range(5):
            val = np.concatenate([parts[c][k] for c in [0,1]])
            tr = np.setdiff1d(np.arange(len(y)), val)
            splits.append((tr,val))
        rule = 'small-minority-stratified'
    assert len(splits)==5
    assert all(len(v)>0 and len(np.unique(y[t]))==2 for t,v in splits)
    assert np.array_equal(np.sort(np.concatenate([v for _,v in splits])),np.arange(len(y)))
    return splits, rule, int(min(np.bincount(y[t],minlength=2).min() for t,_ in splits))

def tune(X,y,seed,grid=None,q2_mode=False):
    folds, rule, min_train = five_folds(y,seed)
    search = GridSearchCV(svm(seed,q2_mode=q2_mode), {'svm__C':C_GRID if grid is None else grid}, cv=folds, scoring='accuracy', n_jobs=1, error_score='raise', refit=True)
    search.fit(X,y)
    return search.best_estimator_, float(search.best_params_['svm__C']), rule, min_train

def metrics(y,p,s):
    return dict(accuracy=accuracy_score(y,p),precision=precision_score(y,p,zero_division=0),
                recall=recall_score(y,p,zero_division=0),f1=f1_score(y,p,zero_division=0),auc=roc_auc_score(y,s))

def self_train(X, labeled_indices, observed_labels, C, seed):
    # Hidden labels are deliberately absent from this function's arguments.
    lab = list(labeled_indices); labels = list(observed_labels)
    remaining = np.setdiff1d(np.arange(len(X)),lab)
    model = svm(seed,C).fit(X[lab], labels)
    audit=[]
    while len(remaining):
        scores = model.decision_function(X[remaining])
        j = int(np.argmax(np.abs(scores)))  # stable row-order tie break
        idx = int(remaining[j]); pseudo = int(model.predict(X[[idx]])[0])
        audit.append((idx,pseudo,float(abs(scores[j]))))
        lab.append(idx); labels.append(pseudo)
        remaining = np.delete(remaining,j)
        model = svm(seed,C).fit(X[lab],labels)
    assert len(set(lab)) == len(X)
    return model,audit

def q1(n_runs=30, out='results'):
    out=Path(out); out.mkdir(exist_ok=True,parents=True)
    X,y,_,_,hashes=load_data(); rows=[]; audits=[]; predictions=[]; splits=[]; pseudo_rows=[]
    with threadpool_limits(limits=1):
        for run in range(1,n_runs+1):
            start=time.time(); seed=SEED+1000+run; rng=np.random.default_rng(seed)
            test=np.concatenate([rng.choice(np.flatnonzero(y==c),int(round(.2*np.sum(y==c))),replace=False) for c in [0,1]])
            test=np.sort(test); train=np.setdiff1d(np.arange(len(y)),test)
            splits.extend(dict(run=run,row=int(i),split=s) for s,ii in [('train',train),('test',test)] for i in ii)
            a,b=X[train],X[test]; ya,yb=y[train],y[test]
            outputs={}
            sup,Csup,_,_=tune(a,ya,seed)
            outputs['Supervised']=[(sup.predict(a),sup.decision_function(a)),(sup.predict(b),sup.decision_function(b))]
            initial=np.sort(np.concatenate([rng.choice(np.flatnonzero(ya==c),int(round(.5*np.sum(ya==c))),replace=False) for c in [0,1]]))
            _,Css,_,_=tune(a[initial],ya[initial],seed)
            ss,pa=self_train(a,initial,ya[initial],Css,seed)
            pseudo_rows.extend(dict(run=run,step=k+1,training_row=i,pseudo_label=p,abs_margin=s) for k,(i,p,s) in enumerate(pa))
            outputs['Self-training']=[(ss.predict(a),ss.decision_function(a)),(ss.predict(b),ss.decision_function(b))]
            scale=MinMaxScaler().fit(a); za,zb=scale.transform(a),scale.transform(b)
            km=KMeans(2,init='random',n_init=30,random_state=seed,max_iter=500).fit(za)
            dist=km.transform(za)
            proportions=np.array([ya[np.argsort(dist[:,j],kind='stable')[:30]].mean() for j in [0,1]])
            km_labels=(proportions>.5).astype(int) # ties -> B independently
            def km_output(z):
                d=km.transform(z); cl=np.argmin(d,axis=1)
                # Footnote 2: softmax of negative Euclidean distances; sum mass of M-labeled centers.
                score=softmax(-d,axis=1) @ km_labels
                return km_labels[cl],score
            outputs['K-means']=[km_output(za),km_output(zb)]
            def spectral(z):
                return SpectralClustering(n_clusters=2,affinity='rbf',gamma=1,assign_labels='kmeans',n_init=20,
                        eigen_solver='arpack',random_state=seed).fit_predict(z)
            cl=spectral(za)
            sp_prop=np.array([ya[cl==j].mean() for j in [0,1]])
            sp_labels=(sp_prop>.5).astype(int)
            joint=spectral(np.vstack([za,zb]))
            identity=float(np.mean(joint[:len(za)]==cl)); flip=float(np.mean(1-joint[:len(za)]==cl))
            use_flip=flip>identity # exact matching tie -> identity
            aligned=1-joint if use_flip else joint
            outputs['Spectral']=[(sp_labels[cl],sp_prop[cl]),(sp_labels[aligned[len(za):]],sp_prop[aligned[len(za):]])]
            audits.append(dict(run=run,seed=seed,C_supervised=Csup,C_self_training=Css,initial_labeled=len(initial),
                pseudo_steps=len(pa),kmeans_inertia=km.inertia_,kmeans_class0=int(km_labels[0]),kmeans_class1=int(km_labels[1]),
                kmeans_vote0=proportions[0],kmeans_vote1=proportions[1],spectral_size0=int(sum(cl==0)),spectral_size1=int(sum(cl==1)),
                spectral_positive_fraction0=sp_prop[0],spectral_positive_fraction1=sp_prop[1],spectral_matching_agreement=max(identity,flip),spectral_flipped=use_flip))
            for method in METHODS:
                for k,(s,truth,idx) in enumerate([('train',ya,train),('test',yb,test)]):
                    pred,score=outputs[method][k]
                    rows.append(dict(run=run,method=method,split=s,**metrics(truth,pred,score)))
                    if run==REP_RUN:
                        predictions.extend(dict(run=run,method=method,split=s,row=int(i),truth=int(t),prediction=int(p),score=float(sc)) for i,t,p,sc in zip(idx,truth,pred,score))
            pd.DataFrame(rows).to_csv(out/'q1_metrics.csv',index=False)
            pd.DataFrame(audits).to_csv(out/'q1_audit.csv',index=False)
            print(f'Q1 run {run}/{n_runs}: {time.time()-start:.1f}s; spectral match={max(identity,flip):.4f}',flush=True)
    pd.DataFrame(predictions).to_csv(out/'q1_representative_predictions.csv',index=False)
    pd.DataFrame(splits).to_csv(out/'q1_splits.csv',index=False)
    pd.DataFrame(pseudo_rows).to_csv(out/'q1_pseudo_labels.csv',index=False)
    summary=pd.DataFrame(rows).groupby(['method','split'],sort=False)[METRICS].mean()
    summary.to_csv(out/'q1_summary.csv')
    return summary

def banknote_split():
    _,_,X,y,_=load_data()
    # One simple random split, independent of all pool sampling. No test-driven choices.
    tr,te=train_test_split(np.arange(len(y)),train_size=900,test_size=472,random_state=SEED+2000,shuffle=True)
    return X,y,np.sort(tr),np.sort(te)

def q2_trial(run, max_size=900):
    with threadpool_limits(limits=1):
        X,y,tr,te=banknote_split(); a,b=X[tr],X[te]; ya,yb=y[tr],y[te]
        seed=SEED+3000+run; rng=np.random.default_rng(seed)
        draws=0; one_class=0; singleton=0
        while True:
            draws+=1; initial=rng.choice(900,10,replace=False)
            counts=np.bincount(ya[initial],minlength=2)
            if counts.min()==0: one_class+=1
            elif counts.min()==1: singleton+=1
            else: break
        rows=[]; orders=[]
        flat_margin_batches=0
        active_tie_seed=seed+200000
        active_tie_rng=np.random.default_rng(active_tie_seed)
        for method in ['Passive','Active']:
            pool=list(initial); remain=np.setdiff1d(np.arange(900),pool)
            passive_rng=np.random.default_rng(seed+100000)
            order=list(initial)
            for size in range(10,max_size+1,10):
                # Canonical order also makes full-pool CV identical for the paired methods.
                idx=np.sort(pool)
                model,C,rule,min_train=tune(a[idx],ya[idx],seed+size,grid=Q2_C_GRID,q2_mode=True)
                rows.append(dict(run=run,method=method,pool_size=size,test_error=1-accuracy_score(yb,model.predict(b)),
                    C=C,cv_rule=rule,min_training_fold_class_count=min_train))
                if size<max_size:
                    if method=='Passive': chosen=passive_rng.choice(remain,10,replace=False)
                    else:
                        # Query labels only after choosing by margins on remaining features.
                        margins=np.abs(model.decision_function(a[remain]))
                        if np.all(margins == margins[0]):
                            # Every candidate is equally uncertain. Avoid class-ordered source rows.
                            chosen=active_tie_rng.choice(remain,10,replace=False)
                            flat_margin_batches+=1
                        else:
                            chosen=remain[np.argsort(margins,kind='stable')[:10]]
                    pool.extend(chosen.tolist()); order.extend(chosen.tolist())
                    remain=np.setdiff1d(remain,chosen)
            assert len(pool)==max_size and len(set(pool))==max_size
            if max_size==900: assert np.array_equal(np.sort(pool),np.arange(900)) and len(remain)==0
            orders.extend(dict(run=run,method=method,acquisition_rank=k+1,training_row=int(i),source_row=int(tr[i])) for k,i in enumerate(order))
        audit=dict(run=run,seed=seed,initial_draws=draws,rejected_one_class=one_class,rejected_singleton=singleton,
                   initial_class0=int(counts[0]),initial_class1=int(counts[1]),initial_pool_shared=True,final_unique_per_method=max_size,
                   active_tie_seed=active_tie_seed,active_flat_margin_batches=flat_margin_batches)
        return rows,orders,audit

def q2(n_runs=50,max_size=900,workers=6,out='results'):
    out=Path(out); out.mkdir(exist_ok=True,parents=True)
    X,y,tr,te=banknote_split()
    pd.DataFrame([dict(row=int(i),split=s,label=int(y[i])) for s,ii in [('train',tr),('test',te)] for i in ii]).to_csv(out/'q2_split.csv',index=False)
    rows=[]; orders=[]; audit=[]; start=time.time()
    os.environ['HW8_SOLVER_LOG_DIR']=str(out/'solver_checks')
    solver_folder=out/'solver_checks'; solver_folder.mkdir(exist_ok=True)
    for previous_log in solver_folder.glob('*.jsonl'): previous_log.unlink()
    from hw8 import q2_trial as worker_trial  # Importable worker for macOS spawn and notebooks.
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures=[executor.submit(worker_trial,r,max_size) for r in range(1,n_runs+1)]
        for f in as_completed(futures):
            try:
                r,o,au=f.result()
            except BaseException:
                for process in executor._processes.values(): process.terminate()
                raise
            rows.extend(r);orders.extend(o);audit.append(au)
            pd.DataFrame(rows).sort_values(['run','method','pool_size']).to_csv(out/'q2_errors.csv',index=False)
            pd.DataFrame(orders).sort_values(['run','method','acquisition_rank']).to_csv(out/'q2_acquisition_order.csv',index=False)
            pd.DataFrame(audit).sort_values('run').to_csv(out/'q2_audit.csv',index=False)
            print(f'Q2 completed {len(audit)}/{n_runs}, trial {au["run"]}, elapsed {time.time()-start:.1f}s',flush=True)
    df=pd.DataFrame(rows)
    assert len(df)==n_runs*2*(max_size//10)
    summary=df.groupby(['method','pool_size']).test_error.agg(['mean','std','count'])
    summary.to_csv(out/'q2_summary.csv')
    return summary

def make_figures(q1_only=False, *, q2_only=False):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':120})
    if not q2_only:
        df=pd.read_csv('results/q1_representative_predictions.csv')
        for method in METHODS:
            fig,axs=plt.subplots(2,2,figsize=(9,6.4),gridspec_kw={'width_ratios':[1.5,1]})
            for i,split in enumerate(['train','test']):
                d=df[(df.method==method)&(df.split==split)]
                fpr,tpr,_=roc_curve(d.truth,d.score)
                axs[i,0].plot(fpr,tpr,label=f'AUC = {roc_auc_score(d.truth,d.score):.4f}')
                axs[i,0].plot([0,1],[0,1],'--',color='gray',lw=.7)
                axs[i,0].set(xlabel='False positive rate',ylabel='True positive rate',title=f'{split.title()} ROC',xlim=(0,1),ylim=(0,1.02));axs[i,0].legend(loc='lower right')
                cm=confusion_matrix(d.truth,d.prediction,labels=[0,1]); ax=axs[i,1]
                ax.imshow(cm,cmap='Blues');ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['B','M'],yticklabels=['B','M'],xlabel='Predicted',ylabel='True',title=f'{split.title()} confusion matrix')
                for x in [0,1]:
                    for z in [0,1]: ax.text(z,x,str(cm[x,z]),ha='center',va='center',color='white' if cm[x,z]>cm.max()/2 else 'black',fontsize=13)
            fig.suptitle(f'Q1(b): {method} - prespecified run {REP_RUN}');fig.tight_layout()
            fig.savefig(f'figures/q1_{method.lower().replace("-","_")}.png',dpi=180);plt.close(fig)
    if q1_only: return
    d=pd.read_csv('results/q2_summary.csv');fig,ax=plt.subplots(figsize=(9,4.5))
    for method,color in [('Passive','#cc6b28'),('Active','#14638e')]:
        s=d[d.method==method];ax.plot(s.pool_size,s['mean'],label=method,color=color,lw=1.8)
    ax.set(xlabel='Number of acquired training labels',ylabel='Mean test error (50 paired trials)',title='Q2(c): Active and passive learning on one fixed test set',xlim=(10,900),ylim=(0,None));ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig('figures/q2_learning_curve.png',dpi=180);plt.close(fig)

def validate():
    q=pd.read_csv('results/q1_metrics.csv');e=pd.read_csv('results/q2_errors.csv');o=pd.read_csv('results/q2_acquisition_order.csv')
    assert len(q)==30*4*2 and q.run.nunique()==30 and not q.isna().any().any()
    assert len(e)==50*90*2 and e.groupby('method').size().eq(4500).all()
    assert e.groupby(['run','method']).pool_size.apply(lambda x:np.array_equal(np.sort(x),np.arange(10,901,10))).all()
    assert e.min_training_fold_class_count.ge(1).all()
    for (run,method),g in o.groupby(['run','method']):
        assert len(g)==900 and g.training_row.nunique()==900
        assert np.array_equal(np.sort(g.training_row),np.arange(900))
    for run in range(1,51):
        a=o[(o.run==run)&(o.method=='Active')].sort_values('acquisition_rank').training_row.to_numpy()
        p=o[(o.run==run)&(o.method=='Passive')].sort_values('acquisition_rank').training_row.to_numpy()
        assert np.array_equal(a[:10],p[:10])
    assert e[e.pool_size==900].pivot(index='run',columns='method',values='test_error').diff(axis=1).iloc[:,-1].eq(0).all()
    summary=q.groupby(['method','split'])[METRICS].mean().sort_index()
    stored=pd.read_csv('results/q1_summary.csv',index_col=[0,1]).sort_index()
    assert np.allclose(summary,stored,atol=1e-14)
    es=e.groupby(['method','pool_size']).test_error.agg(['mean','std','count']).sort_index()
    assert np.allclose(es,pd.read_csv('results/q2_summary.csv',index_col=[0,1]).sort_index(),atol=1e-14)
    rep=pd.read_csv('results/q1_representative_predictions.csv')
    for (method,split),g in rep.groupby(['method','split']):
        truth=metrics(g.truth,g.prediction,g.score)
        row=q[(q.run==REP_RUN)&(q.method==method)&(q.split==split)].iloc[0]
        assert all(np.isclose(truth[k],row[k]) for k in METRICS)
    result=dict(q1_runs=30,q1_metric_rows=len(q),q2_paired_trials=50,q2_errors_per_method=4500,
                all_training_folds_have_two_classes=True,all_final_pools_unique_900=True,paired_initial_pools_identical=True,
                csv_summaries_consistent=True,representative_metrics_consistent=True,final_paired_errors_identical=True)
    Path('results/validation.json').write_text(json.dumps(result,indent=2))
    return result
