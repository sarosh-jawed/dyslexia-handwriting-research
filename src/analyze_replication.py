"""Locked estimands: paired folds -> replicate means -> five-replicate mean.

Component resamples are shared across every seed model. They never treat reused
rows/folds/seeds as independent subjects. Seed intervals are separate conditional
training-RNG sensitivity summaries, not population confidence statements.
"""
from pathlib import Path
import json,hashlib,datetime
import numpy as np,pandas as pd
from scipy.stats import t as student_t
from accepted_statistics import confusion,cm_metrics
ROOT=Path(__file__).resolve().parents[1]
BASES=[1042,2042,3042,4042,5042];CLASSES=['Corrected','Normal','Reversal']
def dump(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def full_metrics(y,p):
    cm=confusion(y,p);m=cm_metrics(cm);tp=np.diag(cm);n=cm.sum(1);den=cm.sum(0)
    result={'n_unique_images':len(y),'correct':int(tp.sum()),'accuracy':float(m['accuracy']),'macro_f1':float(m['macro_f1']),'balanced_recall':float(m['balanced_recall'])}
    for i,c in enumerate(CLASSES):
        result['recall_'+c]=float(m['recall'][i]);result['precision_'+c]=float(tp[i]/den[i]) if den[i] else 0.;result['F1_'+c]=float(2*tp[i]/(n[i]+den[i])) if n[i]+den[i] else 0.;result['support_'+c]=int(n[i])
    return result,cm

def conditional_draws(y,pa,pb,g,fold,R=4000,seed=20261020):
    """pa,pb: five fitted model predictions on same N rows."""
    rng=np.random.RandomState(seed);fold_stats=[];pooleda=[];pooledb=[];eqa=[];eqb=[]
    for k in range(5):
        ids=np.flatnonzero(fold==k);unique,inv=np.unique(g[ids],return_inverse=True);ng=len(unique);count=np.bincount(inv)
        ca=np.zeros((5,ng,9));cb=np.zeros_like(ca)
        for si in range(5):
            np.add.at(ca[si],(inv,y[ids]*3+pa[si,ids]),1)
            np.add.at(cb[si],(inv,y[ids]*3+pb[si,ids]),1)
        aa=[];bb=[];ea=[];eb=[]
        for start in range(0,R,100):
            w=rng.multinomial(ng,np.full(ng,1/ng),size=min(100,R-start))
            aa.append(np.einsum('bn,snc->bsc',w,ca,optimize=True).reshape(-1,5,3,3));bb.append(np.einsum('bn,snc->bsc',w,cb,optimize=True).reshape(-1,5,3,3))
            ea.append(np.einsum('bn,snc->bsc',w,ca/count[None,:,None],optimize=True).reshape(-1,5,3,3));eb.append(np.einsum('bn,snc->bsc',w,cb/count[None,:,None],optimize=True).reshape(-1,5,3,3))
        aa,bb,ea,eb=map(np.concatenate,[aa,bb,ea,eb]);a,b=cm_metrics(aa),cm_metrics(bb)
        fold_stats.append({**{n:b[n]-a[n] for n in ['accuracy','macro_f1','balanced_recall']},**{'recall_'+c:b['recall'][...,ci]-a['recall'][...,ci] for ci,c in enumerate(CLASSES)}});pooleda.append(aa);pooledb.append(bb);eqa.append(ea);eqb.append(eb)
    dist={n:np.mean([v[n] for v in fold_stats],axis=(0,2)) for n in ['accuracy','macro_f1','balanced_recall']+['recall_'+c for c in CLASSES]}
    for name,aa,bb in [('pooled_image_weighted',pooleda,pooledb),('pooled_equal_component_weighted',eqa,eqb)]:
        a,b=cm_metrics(np.sum(aa,axis=0)),cm_metrics(np.sum(bb,axis=0))
        for n in ['accuracy','macro_f1','balanced_recall']:dist[name+'_'+n]=np.mean(b[n]-a[n],axis=1)
        for ci,c in enumerate(CLASSES):dist[name+'_recall_'+c]=np.mean(b['recall'][...,ci]-a['recall'][...,ci],axis=1)
    return dist

def run():
    done=json.loads((ROOT/'provenance/replication_completion.json').read_text());assert done['status']=='complete' and done['completed_fits']==50
    # Record analysis source/protocol before reading any aggregate test outcomes.
    lock={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'stage':'all25 paired predictions saved; before aggregate test metrics','protocol_sha256':sha(ROOT/'protocol.json'),'analysis_source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'src/analyze_replication.py',ROOT/'src/accepted_statistics.py',ROOT/'src/independent_replication_qc.py']}}
    lp=ROOT/'provenance/analysis_lock.json'
    if lp.exists():assert json.loads(lp.read_text())['analysis_source_sha256']==lock['analysis_source_sha256']
    else:dump(lp,lock)
    out=ROOT/'analysis';out.mkdir(exist_ok=True)
    y=np.load(ROOT/'data/y.npy');fold=np.load(ROOT/'data/fold.npy');sub=pd.read_csv(ROOT/'data/subset.csv');g=sub.group_id.to_numpy()
    preds={a:np.full((5,len(y)),-1,np.int64) for a in ['H1','A1']};probs={a:np.full((5,len(y),3),np.nan,np.float32) for a in preds}
    rows=[];paired=[];pooled={};confusions={};costs=[]
    old_cost=json.loads((ROOT/'reference/results/evaluation/costs.json').read_text())
    inherited={r['fold']:r['original_CNN_fit_seconds'] for r in old_cost if r['arm']=='C'}
    assert len(inherited)==5
    score_keys=['accuracy','macro_f1','balanced_recall']+[f'{n}_{c}' for c in CLASSES for n in ['recall','precision','F1']]
    for si,base in enumerate(BASES):
        for k in range(5):
            pair=ROOT/'results'/f'seed{base}'/f'fold{k}';stat=json.loads((pair/'pair_status.json').read_text());assert stat['status']=='pair_complete'
            ids=np.load(pair/'sample_indices.npz')['test'];assert np.array_equal(ids,np.flatnonzero(fold==k))
            for arm in ['H1','A1']:
                a=np.load(pair/arm/'test_predictions.npy');p=np.load(pair/arm/'test_probabilities.npy');assert np.array_equal(p.argmax(1),a)
                assert (preds[arm][si,ids]==-1).all();preds[arm][si,ids]=a;probs[arm][si,ids]=p
                m,cm=full_metrics(y[ids],a);s=json.loads((pair/arm/'status.json').read_text())
                r={'phase':'Pass6','row_kind':'arm_metric','scope':'fold','arm':arm,'base_seed':base,'seed':base+k,'fold':k,'replicates':1,**m,'fit_seconds':s['fit_seconds'],'CPU_process_seconds':s['cpu_process_seconds'],'epochs':s['epochs'],'selected_epoch':s['selected_epoch'],'stored_params':s['params'],'active_branch_params':s['active_branch_params'],'branch_checkpoint_bytes':(pair/arm/'branch_weights.npz').stat().st_size}
                rows.append(r);costs.append({key:r[key] for key in ['arm','base_seed','fold','fit_seconds','CPU_process_seconds','stored_params','active_branch_params','branch_checkpoint_bytes','epochs','selected_epoch']})
                costs[-1]['inherited_CNN_fit_seconds']=inherited[k];costs[-1]['accounted_total_pipeline_fit_seconds']=inherited[k]+s['fit_seconds'];costs[-1]['inherited_CNN_cost_scope']='original authenticated historical runtime; CNN not retrained; timing environments may differ'
                confusions[f'{base}_{k}_{arm}']=cm.tolist()
            ha=preds['H1'][si,ids];aa=preds['A1'][si,ids]
            hm,hc=full_metrics(y[ids],ha);am,ac=full_metrics(y[ids],aa)
            paired.append({'phase':'Pass6','row_kind':'paired_difference','scope':'paired_fold','arm':'H1_minus_A1','base_seed':base,'seed':base+k,'fold':k,'n_unique_images':len(ids),'macro_f1_difference':hm['macro_f1']-am['macro_f1'],'accuracy_difference':hm['accuracy']-am['accuracy'],**{f'recall_{c}_difference':hm['recall_'+c]-am['recall_'+c] for c in CLASSES},'discordant_predictions':int((ha!=aa).sum()),'H1_correct_A1_wrong':int(((ha==y[ids])&(aa!=y[ids])).sum()),'A1_correct_H1_wrong':int(((aa==y[ids])&(ha!=y[ids])).sum())})
        for arm in ['H1','A1']:
            assert (preds[arm][si]>=0).all() and np.isfinite(probs[arm][si]).all()
            a=preds[arm][si];m,cm=full_metrics(y,a);pooled[f'{base}_{arm}']=m;confusions[f'{base}_pooled_{arm}']=cm.tolist()
            rows.append({'phase':'Pass6','row_kind':'arm_metric','scope':'replicate_pooled','arm':arm,'base_seed':base,'fold':'pooled','replicates':1,**m})
            ff=[r for r in rows if r['scope']=='fold' and r['base_seed']==base and r['arm']==arm]
            avg={'phase':'Pass6','row_kind':'arm_metric','scope':'replicate_unweighted_fold_mean','arm':arm,'base_seed':base,'fold':'mean','replicates':1,'n_unique_images':6563}
            for n in score_keys:avg[n]=float(np.mean([r[n] for r in ff]));avg[n+'_fold_sd']=float(np.std([r[n] for r in ff],ddof=1))
            rows.append(avg)
            np.save(out/f'{arm}_seed{base}_OOF_probabilities.npy',probs[arm][si]);np.save(out/f'{arm}_seed{base}_OOF_predictions.npy',a)
        pr=[r for r in paired if r['base_seed']==base]
        h=pooled[f'{base}_H1'];a=pooled[f'{base}_A1']
        paired.append({'phase':'Pass6','row_kind':'paired_difference','scope':'replicate_paired_mean','arm':'H1_minus_A1','base_seed':base,'fold':'mean','n_unique_images':6563,'macro_f1_difference':float(np.mean([r['macro_f1_difference'] for r in pr])),'accuracy_difference':h['accuracy']-a['accuracy'],**{f'recall_{c}_difference':h['recall_'+c]-a['recall_'+c] for c in CLASSES},'discordant_predictions':sum(r['discordant_predictions'] for r in pr),'H1_correct_A1_wrong':sum(r['H1_correct_A1_wrong'] for r in pr),'A1_correct_H1_wrong':sum(r['A1_correct_H1_wrong'] for r in pr)})
    for arm in ['H1','A1']:
        rr=[r for r in rows if r['arm']==arm and r['scope']=='replicate_unweighted_fold_mean'];pp=[pooled[f'{base}_{arm}'] for base in BASES]
        grand={'phase':'Pass6','row_kind':'arm_metric','scope':'mean_of_five_seed_replicates','arm':arm,'base_seed':'all5','fold':'mean','replicates':5,'n_unique_images':6563,'n_repeated_predictions':32815,'macro_f1':float(np.mean([r['macro_f1'] for r in rr])),'macro_f1_seed_sd':float(np.std([r['macro_f1'] for r in rr],ddof=1)),'accuracy':float(np.mean([r['accuracy'] for r in pp])),'accuracy_seed_sd':float(np.std([r['accuracy'] for r in pp],ddof=1)),'pooled_macro_f1_mean':float(np.mean([r['macro_f1'] for r in pp]))}
        for c in CLASSES:
            for n in ['recall','precision','F1']:grand[f'{n}_{c}']=float(np.mean([r[f'{n}_{c}'] for r in pp]));grand[f'{n}_{c}_seed_sd']=float(np.std([r[f'{n}_{c}'] for r in pp],ddof=1))
            grand[f'support_{c}']=int((y==CLASSES.index(c)).sum())
        rows.append(grand)
    replicate_d=np.array([r['macro_f1_difference'] for r in paired if r['scope']=='replicate_paired_mean']);mean=float(replicate_d.mean());sd=float(replicate_d.std(ddof=1));half=float(student_t.ppf(.975,4)*sd/np.sqrt(5));tci=[mean-half,mean+half]
    seed_boot=np.random.RandomState(20261022).choice(replicate_d,size=(4000,5),replace=True).mean(1)
    component={};dists={}
    baseline=np.load(ROOT/'controls/translation_oof_predictions.npy');basepred=np.repeat(baseline[None,:],5,axis=0)
    for name,pa,pb in [('H1_minus_A1',preds['A1'],preds['H1']),('H1_minus_C',basepred,preds['H1']),('A1_minus_C',basepred,preds['A1'])]:
        dist=conditional_draws(y,pa,pb,g,fold);np.savez_compressed(out/f'{name}_component_draws.npz',**dist);dists[name]=dist
        component[name]={n+'_ci95':np.quantile(v,[.025,.975]).tolist() for n,v in dist.items()}
    np.save(out/'seed_mean_bootstrap_draws.npy',seed_boot)
    primary={'estimand':'mean of five replicate means of five paired fold macro-F1 H1-A1 differences','replicate_base_seeds':BASES,'replicate_mean_differences':replicate_d.tolist(),'mean_difference':mean,'seed_sd':sd,'seed_standard_error':sd/np.sqrt(5),'approximate_seed_t_ci95':tci,'seed_bootstrap_sensitivity_ci95':np.quantile(seed_boot,[.025,.975]).tolist(),'component_conditional_ci95':component['H1_minus_A1']['macro_f1_ci95'],'positive_replicates':int((replicate_d>0).sum()),'negative_replicates':int((replicate_d<0).sum()),'zero_replicates':int((replicate_d==0).sum()),'positive_fold_seed_pairs':sum(r['macro_f1_difference']>0 for r in paired if r['scope']=='paired_fold'),'negative_fold_seed_pairs':sum(r['macro_f1_difference']<0 for r in paired if r['scope']=='paired_fold'),'unique_images':6563,'paired_model_fits':50,'conditional_interpretation':'Seed t interval assumes approximate independent RNG streams conditional on fixed data/folds/frozenCNN. Component interval conditions on all fitted predictions and recorded groups. Neither is a population or writer-independent CI; no combined unconditional interval.'}
    paired.append({'phase':'Pass6','row_kind':'paired_difference','scope':'mean_of_five_replicate_differences','arm':'H1_minus_A1','base_seed':'all5','fold':'mean','replicates':5,'n_unique_images':6563,'macro_f1_difference':mean,'macro_f1_seed_sd':sd,'seed_t_ci_low':tci[0],'seed_t_ci_high':tci[1],'component_ci_low':primary['component_conditional_ci95'][0],'component_ci_high':primary['component_conditional_ci95'][1]})
    table=pd.DataFrame(rows+paired);table.to_csv(ROOT/'Pass6_Attention_Replication_Results.csv',index=False)
    historical=pd.read_csv(ROOT/'reference/Dyslexia_Pass5_Hybrid_Results.csv');historical.insert(0,'phase','Pass5_verified');historical.insert(1,'row_kind','arm_metric');historical=historical.rename(columns={'n':'n_unique_images'});historical['replicates']=1;historical['base_seed']='original42';historical['verification']='all original payload hashes and model probabilities independently verified in Pass6'
    for idx,row in historical.iterrows():
        arm=row['arm'];pr=baseline if arm=='C' else np.load(ROOT/'reference/results/evaluation'/f'{arm}_oof_predictions.npy')
        if row['scope'] in ['fold','pooled']:
            take=np.flatnonzero(fold==int(row['fold'])) if row['scope']=='fold' else np.arange(len(y));extra,_=full_metrics(y[take],pr[take])
            for key,value in extra.items():
                if key not in ['accuracy','macro_f1','balanced_recall']:historical.loc[idx,key]=value
    pd.concat([historical,table],ignore_index=True).to_csv(ROOT/'FINAL_Results_and_Ablations.csv',index=False)
    pd.DataFrame(costs).to_csv(out/'training_costs_per_fold.csv',index=False)
    pipeline=[]
    for arm in ['H1','A1']:
        for base in BASES:
            rr=[r for r in costs if r['arm']==arm and r['base_seed']==base]
            pipeline.append({'arm':arm,'base_seed':base,'incremental_branch_fit_seconds':sum(r['fit_seconds'] for r in rr),'inherited_CNN_fit_seconds':sum(inherited.values()),'accounted_total_five_fold_pipeline_fit_seconds':sum(r['accounted_total_pipeline_fit_seconds'] for r in rr),'interpretation':'accounting sum of historical CNN and current branch fits; not newly timed end-to-end run'})
    pd.DataFrame(pipeline).to_csv(out/'five_fold_pipeline_costs.csv',index=False)
    dump(out/'primary_attention_result.json',primary);dump(out/'component_intervals.json',component);dump(out/'confusion_matrices.json',confusions);dump(out/'pooled_metrics_by_seed.json',pooled);dump(out/'training_costs.json',costs)
    # Every source/class cell and component sensitivity is preserved.
    strata=[];sensitivity=[]
    for si,base in enumerate(BASES):
        for arm in ['H1','A1']:
            for (cl,source),block in sub.groupby(['cls','group']):
                ids=block.index.to_numpy();a=preds[arm][si,ids];strata.append({'base_seed':base,'arm':arm,'class':cl,'source':source,'n':len(ids),'correct':int((a==y[ids]).sum()),'accuracy':float((a==y[ids]).mean())})
            for name,take in [('giant_component',g==6276),('without_giant_component',g!=6276)]:
                m,cm=full_metrics(y[take],preds[arm][si,take]);sensitivity.append({'base_seed':base,'arm':arm,'subset':name,**m})
    pd.DataFrame(strata).to_csv(out/'source_class_metrics.csv',index=False);pd.DataFrame(sensitivity).to_csv(out/'component_sensitivity.csv',index=False)
    support=(mean>0 and tci[0]>0 and primary['component_conditional_ci95'][0]>0)
    decision={'status':'complete_50_fit_experiment','attention_superiority_supported_on_both_conditional_checks':support,'verdict':'exploratory conditional evidence of an attention advantage' if support else 'attention-specific superiority not established','primary':primary,'no_best_seed_selection':True,'no_new_architecture_search':True,'historical_Pass5_verified':True}
    dump(out/'decision.json',decision);print(json.dumps(decision,indent=2))
if __name__=='__main__':run()
