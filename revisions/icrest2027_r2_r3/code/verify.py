"""Independent split, fit, scoring, and conditional uncertainty checks."""
import itertools
import hashlib
import json
import math
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, f1_score
from prepare import ROOT, P2, P6, RES, QC, SPL, SEEDS, SOURCES, ARMS, digest, read, record

def bootstrap_cms(y, predictions, groups, folds):
    """Aggregate per-group counts via independent indexing and matrix products."""
    rng=np.random.RandomState(20261020);by_fold=[]
    for k in sorted(set(folds)):
        ix=np.where(folds==k)[0]
        group,code=np.unique(groups[ix],return_inverse=True)
        ng=len(group)
        mats=[np.bincount(code*9+y[ix]*3+p[ix],minlength=ng*9).reshape(ng,9) for p in predictions]
        count=np.concatenate(mats,axis=1).astype(float)
        samples=[]
        for _ in range(40):
            draws=rng.multinomial(ng,np.repeat(1/ng,ng),100)
            samples.append((draws@count).reshape(100,len(mats),3,3))
        by_fold.append(np.concatenate(samples))
    return np.stack(by_fold)
def f1_from(cm):
    support=cm.sum(axis=-1)+cm.sum(axis=-2)
    diag=np.diagonal(cm,axis1=-2,axis2=-1)
    return np.divide(2*diag,support,out=np.zeros_like(diag,dtype=float),where=support!=0)
def acc_from(cm):return np.trace(cm,axis1=-2,axis2=-1)/cm.sum(axis=(-2,-1))
def check_close(a,b):np.testing.assert_allclose(a,b,rtol=0,atol=1e-12,equal_nan=True)

def verify():
    tables=ROOT/'tables'
    def table(s):
        try:return pd.read_csv(tables/(s+'.csv'))
        except pd.errors.EmptyDataError:return pd.DataFrame()
    part=table('partition_audit').set_index('split')
    fold_rows=table('R3_fold_metrics');seed_rows=table('R3_seed_metrics');means=table('R3_model_summary')
    r2=table('R2_source_results');cl=table('R2_class_results');cmrows=table('R2_confusions');sci=table('R2_conditional_intervals')
    pair=table('R3_effects')
    df=pd.read_csv(P2/'data/subset.csv');x=np.load(P2/'data/X28.npy');y=np.load(P2/'data/y.npy');fold=np.load(P2/'data/fold.npy')
    group=df.group_id.to_numpy();class_names=['Corrected','Normal','Reversal'];assert df.cls.tolist()==[class_names[v] for v in y]
    assert len(df)==6563 and len(np.unique(group))==5568 and np.array_equal(np.bincount(y),[2063,2600,1900])
    assert digest(P2/'data/X28.npy')=='fb5c15606fa2962d862443ed396cd4beecdf5da8084e1ce8e7e224eda5d36bf3'
    assert all(hashlib.md5(img.tobytes()).hexdigest()==nh and hashlib.md5(img[:,::-1].tobytes()).hexdigest()==nm for img,nh,nm in zip(x,df.nh,df.nh_mirror))
    for key,q in part.iterrows():
        z=np.load(SPL/(key+'.npz'));fit,va,te,pu=(z[n] for n in ['fit','validation','test','purged_source_rows'])
        assert np.array_equal(np.sort(np.r_[fit,va,te,pu]),np.arange(len(y)))
        for a,b in itertools.combinations([fit,va,te],2):
            assert set(group[a]).isdisjoint(group[b])
            assert set(df.nh[a]).isdisjoint(df.nh_mirror[b])
        for field,ix in [('fit',fit),('validation',va),('test',te)]:
            assert q[field]==len(ix)
            for j,c in enumerate(class_names):assert q[field+'_'+c.lower()]==sum(y[ix]==j)
        assert len(pu)==q.purged and len(set(group[pu]))==q.purged_groups
        if key[0]=='S':
            src=SOURCES[int(key[1:])-1]
            assert np.array_equal(te,np.where(df.group==src)[0])
            test_groups=set(group[te]);assert set(pu)=={i for i in np.where(df.group!=src)[0] if group[i] in test_groups}
        else:assert np.array_equal(te,np.flatnonzero(fold==int(key[1:])))
    ledger=table('run_ledger');new=ledger[(ledger.origin=='new')&(ledger.status=='complete')]
    for r in new.itertuples():
        key=r.split;out=ROOT/'private/jobs'/f'{key}_{r.seed}_{r.model}';s=read(out/'complete.json');hist=read(out/'history.json')
        assert s['completed'] and s['identity']['seed']==r.seed and len(hist)==r.epochs
        best=min(hist[5:],key=lambda h:h['val_loss'])['epoch']
        assert best==r.selected_epoch==s['selected_epoch'] and (len(hist)==40 or len(hist)-best==6)
        for filename,h in s['files'].items():assert digest(out/filename)==h
        z=np.load(out/'predictions.npz');sp=np.load(SPL/(key+'.npz'));ids=z['row_id']
        val_only=key.startswith('S') and r.model=='CNN'
        assert np.array_equal(ids,sp['validation' if val_only else 'test']) and np.array_equal(y[ids],z['truth'])
        assert np.all(np.isfinite(z['probability'])) and np.allclose(z['probability'].sum(1),1,atol=1e-6)
        assert np.array_equal(z['prediction'],np.argmax(z['probability'],axis=1))
        if key.startswith('S') and r.model!='CNN':
            parent=ROOT/'private/jobs'/f'{key}_{r.seed}_CNN'
            assert digest(parent/'weights.npz')==s['identity']['backbone_sha256']
            assert read(parent/'complete.json')['identity']['split_sha256']==s['identity']['split_sha256']==digest(SPL/(key+'.npz'))
            assert s['frozen_before']==s['frozen_after']==read(parent/'complete.json')['core_weight_sha256']
            target=y[ids];pred=z['prediction'];present=np.unique(target)
            cm=confusion_matrix(target,pred,labels=[0,1,2]);mid=r2.query('source==@key and model==@r.model').iloc[0]
            check_close([accuracy_score(target,pred),f1_score(target,pred,average='macro',labels=[0,1,2],zero_division=0),f1_score(target,pred,labels=present,average='macro',zero_division=0)],[mid.accuracy,mid.macro_f1_full,mid.macro_f1_present])
            cc=cl.query('source==@key and model==@r.model').set_index('label').loc[class_names]
            check_close(cc.recall,np.divide(cm.diagonal(),cm.sum(1),out=np.full(3,np.nan),where=cm.sum(1)>0))
            check_close(cc.precision,np.divide(cm.diagonal(),cm.sum(0),out=np.full(3,np.nan),where=cm.sum(0)>0))
            refs=cmrows.query('source==@key and model==@r.model').pivot(index='actual',columns='predicted',values='n')
            check_close(cm,refs.loc[class_names,class_names])
            draws=bootstrap_cms(target,[pred],group[ids],np.zeros(len(ids),int))[0,:,0]
            for met,d in [('accuracy',acc_from(draws)),('macro_f1_full',f1_from(draws).mean(-1)),('macro_f1_present',f1_from(draws)[...,present].mean(-1))]:
                v=sci.query('source==@key and model==@r.model and metric==@met').iloc[0]
                check_close(np.quantile(d,[.025,.975]),[v.ci_low,v.ci_high])
    pts={}; allfold={};allseed={}
    for arm in ['CNN',*ARMS]:
        p=np.full((5,len(y)),-1,int)
        for s,base in enumerate(SEEDS):
            if arm!='CNN':
                pre=RES/'analysis'/f'{arm}_seed{base}_OOF'
                p[s]=np.load(str(pre)+'_predictions.npy')
                assert np.array_equal(p[s],np.load(str(pre)+'_probabilities.npy').argmax(1))
            values=[]
            for k in range(5):
                ids=np.where(fold==k)[0];actual=base+k
                if arm=='CNN':
                    path=ROOT/'private/jobs'/f'F{k}_{actual}_CNN'
                    if not (path/'complete.json').exists():continue
                    with np.load(path/'predictions.npz') as z:p[s,ids]=z['prediction']
                else:
                    rec=read(QC/f'results/seed{base}/fold{k}/pair_status.json')
                    assert rec['membership_sha256']==digest(SPL/f'F{k}.npz') and rec['seed']==actual and not rec['test_metrics_used_for_selection']
                score=f1_score(y[ids],p[s,ids],average='macro');acc=accuracy_score(y[ids],p[s,ids]);values.append(score)
                rr=fold_rows.query('model==@arm and base_seed==@base and fold==@k').iloc[0]
                check_close([acc,score],[rr.accuracy,rr.macro_f1]);assert rr.actual_seed==actual
                allfold[(arm,base,k)]=(acc,score)
            if len(values)==5:
                avg=np.mean(values);pooled=accuracy_score(y,p[s])
                recall=precision_recall_fscore_support(y,p[s],labels=[0,1,2],zero_division=0)[1]
                rr=seed_rows.query('model==@arm and base_seed==@base').iloc[0]
                check_close([pooled,avg,*recall],[rr.accuracy,rr.macro_f1,*[rr['recall_'+n] for n in class_names]])
                allseed[(arm,base)]=(pooled,avg,*recall)
        if (p>=0).all():
            pts[arm]=p;block=np.array([allseed[(arm,b)] for b in SEEDS]);rr=means.query('model==@arm').iloc[0]
            for col,j in zip(['accuracy','macro_f1']+['recall_'+c for c in class_names],range(5)):
                check_close([rr[col],rr[col+'_seed_sd']],[block[:,j].mean(),block[:,j].std(ddof=1)])
    for r in table('R3_fold_paired_differences').itertuples():
        a,b=r.contrast.split(' minus ');check_close(np.subtract(allfold[a,r.base_seed,r.fold],allfold[b,r.base_seed,r.fold]),[r.accuracy_diff,r.macro_f1_diff])
    for r in table('R3_seed_paired_differences').itertuples():
        a,b=r.contrast.split(' minus ');check_close(np.subtract(allseed[a,r.base_seed],allseed[b,r.base_seed]),[r.accuracy_diff,r.macro_f1_diff,*[getattr(r,'recall_'+n+'_diff') for n in class_names]])
    for cname in pair.contrast.unique():
        a,b=cname.split(' minus ')
        cube=bootstrap_cms(y,[*pts[a],*pts[b]],group,fold)
        aa=acc_from(cube.sum(0));ff=f1_from(cube).mean(-1).mean(0)
        for j,(met,draw) in enumerate([('accuracy',aa),('macro_f1',ff)]):
            dist=draw[:,:5].mean(1)-draw[:,5:].mean(1)
            row=pair.query('contrast==@cname and metric==@met').iloc[0]
            d=np.array([allseed[(a,s)][j]-allseed[(b,s)][j] for s in SEEDS])
            check_close(np.quantile(dist,[.025,.975]),[row.group_ci_low,row.group_ci_high])
            check_close([d.mean(),d.std(ddof=1)],[row.effect,row.seed_sd])
            delta=2.7764451051978*d.std(ddof=1)/math.sqrt(5)
            check_close([d.mean()-delta,d.mean()+delta],[row.conditional_seed_t_low,row.conditional_seed_t_high])
    if len(new)==40:
        assert len(ledger)==90 and not (ledger.status!='complete').any()
        cnn_initial=[]
        for base in SEEDS:
            for k in range(5):
                state=read(ROOT/'private/jobs'/f'F{k}_{base+k}_CNN/complete.json')
                assert state['parameters']==766627 and state['trainable_parameters']==765923
                cnn_initial.append(state['initial_weight_sha256'])
        assert len(set(cnn_initial))==25
        for i in range(1,6):
            a,b=[read(ROOT/'private/jobs'/f'S{i}_42_{arm}/complete.json') for arm in ARMS]
            assert a['initial_weight_sha256']==b['initial_weight_sha256']
            assert a['identity']['backbone_sha256']==b['identity']['backbone_sha256']
            assert a['parameters']==b['parameters']==878375
            assert a['trainable_parameters']==b['trainable_parameters']==111748
        old_cnn=np.load(RES/'controls/translation_oof_predictions.npy')
        check_close(old_cnn,np.load(P2/'results/comparison/translation_oof_predictions.npy'))
        old_acc=accuracy_score(y,old_cnn)
        old_f1=np.mean([f1_score(y[fold==k],old_cnn[fold==k],average='macro') for k in range(5)])
        assert round(100*old_acc,4)==90.1569 and round(old_f1,6)==.901142
    historical=read(RES/'analysis/primary_attention_result.json')
    check_close(historical['mean_difference'],pair[(pair.contrast=='H1 minus A1')&(pair.metric=='macro_f1')].effect.iloc[0])
    qa={'status':'passed for available evidence','dataset_rows':len(y),'groups':len(set(group)),'validated_partitions':len(part),'zero_group_intersections':True,'R2_branch_evaluations':len(r2),'R2_source_backbones':int(sum((new.experiment=='R2')&(new.model=='CNN'))),'R3_new_CNN_evaluations':int(sum(new.experiment=='R3')),'historical_branch_evaluations':int(sum(ledger.origin=='historical Pass6')),'all_required_fits_complete':len(new)==40,'source_metric_CI_recomputation':True,'matched_model_CI_recomputation':True,'QA_methods':'Independent sklearn scores and separate group count matrices; source, seed and fold integrity independently reconstructed. Historical training conduct verified from hash-verified archive records, no historical retraining.'}
    record(ROOT/'qa/verification.json',qa);print(json.dumps(qa,indent=2))
if __name__=='__main__':verify()
