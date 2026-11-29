"""Aggregate authenticated test predictions. Partial fits never enter a seed mean."""
import sys
import numpy as np
import pandas as pd
from prepare import ROOT,P2,P6,RES,QC,SEEDS,SOURCES,ARMS,SPL,read,digest
from run import RUNS,name,joblist,signature,validate
sys.path.insert(0,str(P6/'src'))
from analyze_replication import conditional_draws,full_metrics
from accepted_statistics import cm_metrics,confusion
from scipy.stats import t
CLASSES=('Corrected','Normal','Reversal')
TABLE=ROOT/'tables'
def save(rows,f):
    pd.DataFrame(rows).to_csv(TABLE/(f+'.csv'),index=False)
def stats(y,p):
    m,cm=full_metrics(y,p)
    return {k:v for k,v in m.items() if k in ('accuracy','macro_f1') or k.startswith('recall_')},cm

def analyze():
    sub=pd.read_csv(P2/'data/subset.csv'); y=np.load(P2/'data/y.npy'); f=np.load(P2/'data/fold.npy'); g=sub.group_id.to_numpy()
    ledger=[]; oof={};source_rows=[];classes=[];cms=[];intervals=[];fd=[];sd=[];summ=[];contrasts=[];pairrows=[];seed_effects=[]
    for arm in ARMS:
        oof[arm]=np.stack([np.load(RES/'analysis'/f'{arm}_seed{seed}_OOF_predictions.npy') for seed in SEEDS])
    oof['CNN']=np.full((5,len(y)),-1,int)
    for key,seed,arm in joblist():
        out=RUNS/name(key,seed,arm)
        row={'experiment':'R2' if key[0]=='S' else 'R3','split':key,'seed':seed,'model':arm}
        if not (out/'complete.json').exists():
            row.update(status='pending',reason='no validated completed fit');ledger.append(row);continue
        status=validate(out,signature(key,seed,arm,False))
        row.update(status='complete',origin='new',epochs=status['epochs'],selected_epoch=status['selected_epoch'],seconds=status['seconds'],split_sha256=status['identity']['split_sha256'],weights_sha256=status['files']['weights.npz'],backbone_sha256=status['identity'].get('backbone_sha256'),total_parameters=status['parameters'],trainable_parameters=status['trainable_parameters'])
        ledger.append(row)
        if status['prediction_partition']!='test':continue
        z=np.load(out/'predictions.npz');idx=z['row_id'];p=z['prediction']
        assert np.array_equal(z['truth'],y[idx]) and np.array_equal(idx,np.load(SPL/(key+'.npz'))['test']) and np.array_equal(z['probability'].argmax(1),p)
        if key.startswith('F'):
            k=int(key[1:]);oof[arm][SEEDS.index(seed-k),idx]=p;continue
        target=y[idx];m,cm=stats(target,p);present=np.flatnonzero(cm.sum(1))
        present_f1=cm_metrics(cm,present)['macro_f1']
        source_rows.append(dict(source=key,source_name=SOURCES[int(key[1:])-1],model=arm,seed=seed,n=len(idx),correct=int(cm.trace()),accuracy=m['accuracy'],macro_f1_full=m['macro_f1'],macro_f1_present=present_f1))
        for i,label in enumerate(CLASSES):
            actual=cm[i].sum();predicted=cm[:,i].sum()
            classes.append(dict(source=key,model=arm,label=label,support=actual,predicted=predicted,precision=cm[i,i]/predicted if predicted else None,recall=cm[i,i]/actual if actual else None))
            for j,col in enumerate(CLASSES):cms.append(dict(source=key,model=arm,actual=label,predicted=col,n=cm[i,j]))
        # Conditional interval per source; original present label set is fixed in resamples.
        unique,inv=np.unique(g[idx],return_inverse=True);ng=len(unique);ca=np.zeros((ng,9))
        np.add.at(ca,(inv,3*target+p),1);rng=np.random.RandomState(20261020)
        vals=[]
        for _ in range(40):
            w=rng.multinomial(ng,np.full(ng,1/ng),size=100);mat=(w@ca).reshape(-1,3,3)
            vals.extend(np.stack([cm_metrics(mat)['accuracy'],cm_metrics(mat)['macro_f1'],cm_metrics(mat,present)['macro_f1']],axis=1))
        for j,metric in enumerate(('accuracy','macro_f1_full','macro_f1_present')):
            lo,hi=np.quantile(np.asarray(vals)[:,j],[.025,.975]);intervals.append(dict(source=key,model=arm,metric=metric,groups=ng,ci_low=lo,ci_high=hi))
    for arm in ('CNN',*ARMS):
        for s,base in enumerate(SEEDS):
            fold_f1=[];fold_acc=[]
            for k in range(5):
                ids=np.flatnonzero(f==k);pred=oof[arm][s,ids]
                if (pred<0).any():continue
                if arm!='CNN':
                    hist=read(QC/f'results/seed{base}/fold{k}/{arm}/status.json')
                    ledger.append(dict(experiment='R3',split=f'F{k}',seed=base+k,model=arm,status='complete',origin='historical Pass6',epochs=hist['epochs'],selected_epoch=hist['selected_epoch'],total_parameters=hist['params'],trainable_parameters=hist['trainable_branch_params'],active_branch_parameters=hist['active_branch_params'],split_sha256=digest(SPL/f'F{k}.npz')))
                met,_=stats(y[ids],pred);fold_f1.append(met['macro_f1']);fold_acc.append(met['accuracy'])
                fd.append(dict(model=arm,base_seed=base,fold=k,actual_seed=base+k,n=len(ids),**met))
            if len(fold_f1)==5:
                pooled,_=stats(y,oof[arm][s]);pooled['macro_f1']=np.mean(fold_f1)
                sd.append(dict(model=arm,base_seed=base,n=len(y),**pooled,fold_accuracy_sd=np.std(fold_acc,ddof=1),fold_macro_f1_sd=np.std(fold_f1,ddof=1)))
        frame=pd.DataFrame([r for r in sd if r['model']==arm])
        if len(frame)==5:
            row={'model':arm,'seeds':5,'n_unique':len(y),'fold_seed_jobs':25}
            for col in ('accuracy','macro_f1',*['recall_'+c for c in CLASSES]):
                row[col]=frame[col].mean();row[col+'_seed_sd']=frame[col].std(ddof=1)
            summ.append(row)
    ff=pd.DataFrame(fd);ss=pd.DataFrame(sd)
    for a,b in [('H1','CNN'),('A1','CNN'),('H1','A1')]:
        for scope,frame,keys,dest in [('fold',ff,['base_seed','fold','actual_seed'],pairrows),('seed',ss,['base_seed'],seed_effects)]:
            left=frame[frame.model==a].set_index(keys);right=frame[frame.model==b].set_index(keys)
            ix=left.index.intersection(right.index)
            for fields in ix:
                row=dict(zip(keys,fields if isinstance(fields,tuple) else (fields,)))
                row['contrast']=a+' minus '+b
                for col in ('accuracy','macro_f1',*['recall_'+c for c in CLASSES]):
                    row[col+'_diff']=left.loc[fields,col]-right.loc[fields,col]
                dest.append(row)
        if np.any(oof[a]<0) or np.any(oof[b]<0):continue
        draws=conditional_draws(y,oof[b],oof[a],g,f)
        np.savez_compressed(TABLE/f'bootstrap_{a}_minus_{b}.npz',macro_f1=draws['macro_f1'],accuracy=draws['pooled_image_weighted_accuracy'])
        for col,dist in [('accuracy',draws['pooled_image_weighted_accuracy']),('macro_f1',draws['macro_f1'])]:
            delta=np.array([r[col+'_diff'] for r in seed_effects if r['contrast']==a+' minus '+b])
            mean=delta.mean();st=delta.std(ddof=1);half=t.ppf(.975,4)*st/np.sqrt(5);lo,hi=np.quantile(dist,[.025,.975])
            contrasts.append(dict(contrast=a+' minus '+b,metric=col,effect=mean,seed_sd=st,group_ci_low=lo,group_ci_high=hi,conditional_seed_t_low=mean-half,conditional_seed_t_high=mean+half,seeds_positive=int(np.sum(delta>0)),seeds_negative=int(np.sum(delta<0))))
    for rows,title in [(ledger,'run_ledger'),(source_rows,'R2_source_results'),(classes,'R2_class_results'),(cms,'R2_confusions'),(intervals,'R2_conditional_intervals'),(fd,'R3_fold_metrics'),(sd,'R3_seed_metrics'),(summ,'R3_model_summary'),(pairrows,'R3_fold_paired_differences'),(seed_effects,'R3_seed_paired_differences'),(contrasts,'R3_effects')]:save(rows,title)
if __name__=='__main__':analyze()
