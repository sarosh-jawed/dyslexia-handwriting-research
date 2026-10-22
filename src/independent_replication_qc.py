"""Separate sklearn metrics, interval readback and all50 fresh model readbacks."""
from common import *
from pair_io import restore,bn_sha
from hybrid import build
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix,recall_score,precision_score
from scipy.stats import t as student_t
import datetime,zipfile,gc
BASES=[1042,2042,3042,4042,5042];CLASSES=['Corrected','Normal','Reversal']
checks=[]
def ck(name,condition):
    checks.append({'check':name,'passed':bool(condition)})
    if not condition:raise AssertionError(name)
def run():
    x,y,fold,sub=load_data();g=sub.group_id.to_numpy();tab=pd.read_csv(ROOT/'Pass6_Attention_Replication_Results.csv');analysis=ROOT/'analysis'
    original=json.loads((ROOT/'reference/SOURCE_AND_FILE_MANIFEST.json').read_text());ck('302 original payload hashes preserved',all((ROOT/'reference'/r['path']).stat().st_size==r['bytes'] and sha(ROOT/'reference'/r['path'])==r['sha256'] for r in original))
    lock=json.loads((ROOT/'provenance/replication_lock.json').read_text());ck('training source lock unchanged',all(sha(ROOT/p)==h for p,h in lock['source_sha256'].items()));ck('protocol unchanged',sha(ROOT/'protocol.json')==lock['protocol_sha256']);ck('fixed files unchanged',all(sha(ROOT/p)==h for p,h in lock['immutable_file_sha256'].items()))
    ck('fixed class counts',np.array_equal(np.bincount(y),[2063,2600,1900]));ck('label alignment',np.array_equal(sub.cls.map(dict(zip(CLASSES,range(3)))),y));ck('recorded group count',len(np.unique(g))==5568)
    allpred={arm:np.full((5,6563),-1,np.int64) for arm in ['H1','A1']};reloads=[];repdiff=[];paircount=0;fitcount=0
    for si,base in enumerate(BASES):
        fold_d=[]
        for k in range(5):
            pair=ROOT/'results'/f'seed{base}'/f'fold{k}';pstat=json.loads((pair/'pair_status.json').read_text());ck(f'{base}/{k} pair complete',pstat['status']=='pair_complete');paircount+=1
            ck(f'{base}/{k} locked seed',pstat['seed']==base+k);ck(f'{base}/{k} same runtime',pstat['same_runtime_for_both_arms'] and pstat['fits'][0]['environment']==pstat['fits'][1]['environment'])
            ck(f'{base}/{k} matched common init',pstat['fits'][0]['initial_weights_sha256']==pstat['fits'][1]['initial_weights_sha256'])
            ids=np.load(pair/'sample_indices.npz');ref=np.load(ROOT/'controls'/f'fold{k}/sample_indices.npz')
            ck(f'{base}/{k} exact original membership',all(np.array_equal(ids[n],ref[n]) for n in ref.files));test=ids['test'];ck(f'{base}/{k} saved outer indices',np.array_equal(test,np.flatnonzero(fold==k)))
            for a,b in [('fit','validation'),('fit','test'),('validation','test')]:ck(f'{base}/{k} no {a}-{b} group overlap',not set(g[ids[a]])&set(g[ids[b]]))
            fresh=build(k,True,base+k);initial_attention=[a.copy() for a in fresh.attention.get_weights()];initial_LN1=[a.copy() for a in fresh.ln1.get_weights()]
            ck(f'{base}/{k} independent initial full hash',weight_sha(fresh)==pstat['matched_initialization_sha256']);del fresh;gc.collect()
            preds={}
            for arm in ['H1','A1']:
                s=json.loads((pair/arm/'status.json').read_text());hist=json.loads((pair/arm/'history.json').read_text());fitcount+=1
                ck(f'{base}/{k}/{arm} val-only epoch',s['selected_epoch']==min(hist[5:],key=lambda z:z['val_loss'])['epoch'])
                ck(f'{base}/{k}/{arm} locked fitting opportunities',len(hist)<=40 and s['n_fit']==len(ids['fit']) and s['n_validation']==len(ids['validation']))
                ck(f'{base}/{k}/{arm} freeze and gradient',s['CNN_and_BN_unchanged'] and s['gradient_probe']['frozen_CNN_and_BatchNorm_after_step'] and (s['gradient_probe']['attention_gradient_L2']>0 if arm=='H1' else s['gradient_probe']['attention_gradient_L2']==0))
                ck(f'{base}/{k}/{arm} checkpoint byte hash',sha(pair/arm/'branch_weights.npz')==s['checkpoint']['sha256'])
                m=restore(k,base+k,arm,pair/arm/'branch_weights.npz',s['full_final_weights_sha256']);ck(f'{base}/{k}/{arm} frozen and BN bytes',m.frozen_sha()==s['frozen_sha256'] and bn_sha(m)==s['BN_sha256'])
                attention_change=float(np.sqrt(sum(np.square(a-b).sum() for a,b in zip(initial_attention,m.attention.get_weights()))))
                ck(f'{base}/{k}/{arm} actual restored attention change',attention_change>0 if arm=='H1' else attention_change==0)
                ck(f'{base}/{k}/{arm} attention change matches logged value',np.isclose(attention_change,s['attention_weight_change_L2'],atol=1e-10,rtol=1e-7))
                if arm=='A1':ck(f'{base}/{k} disabled LN1 unchanged',all(np.array_equal(a,b) for a,b in zip(initial_LN1,m.ln1.get_weights())))
                prob=batched(m,x[test]);saved=np.load(pair/arm/'test_probabilities.npy');a=np.load(pair/arm/'test_predictions.npy');ck(f'{base}/{k}/{arm} valid arrays',saved.shape==(len(test),3) and np.isfinite(saved).all() and (saved>=0).all() and np.allclose(saved.sum(1),1,atol=1e-6));ck(f'{base}/{k}/{arm} stored argmax',np.array_equal(saved.argmax(1),a))
                ck(f'{base}/{k}/{arm} fresh probability restoration',np.allclose(prob,saved,atol=1e-6,rtol=1e-5));ck(f'{base}/{k}/{arm} fresh classification restoration',np.array_equal(prob.argmax(1),a))
                if arm=='H1':
                    off=batched(m,x[test],gate_off=True);fixed=np.load(ROOT/'controls'/f'fold{k}/probabilities.npy')
                    ck(f'{base}/{k} independent gate-off CNN recovery',np.allclose(off,fixed,atol=1e-6,rtol=1e-5) and np.array_equal(off.argmax(1),fixed.argmax(1)))
                reloads.append({'base_seed':base,'fold':k,'arm':arm,'max_abs_probability_error':float(abs(prob-saved).max()),'labels_identical':True,'full_weights_sha256_verified':True})
                ck(f'{base}/{k}/{arm} no fit-time outer predictions',not s['outer_prediction_during_fit']);r=tab[(tab.scope=='fold')&(tab.arm==arm)&(tab.base_seed.astype(str)==str(base))&(tab.fold.astype(str)==str(k))].iloc[0]
                ck(f'{base}/{k}/{arm} accuracy',abs(r.accuracy-accuracy_score(y[test],a))<1e-14);ck(f'{base}/{k}/{arm} macroF1',abs(r.macro_f1-f1_score(y[test],a,average='macro'))<1e-14)
                ck(f'{base}/{k}/{arm} all recalls',np.allclose([r['recall_'+c] for c in CLASSES],recall_score(y[test],a,average=None),atol=1e-14));ck(f'{base}/{k}/{arm} all precision',np.allclose([r['precision_'+c] for c in CLASSES],precision_score(y[test],a,average=None),atol=1e-14));ck(f'{base}/{k}/{arm} all supports',np.array_equal([r['support_'+c] for c in CLASSES],np.bincount(y[test],minlength=3)));ck(f'{base}/{k}/{arm} all class F1',np.allclose([r['F1_'+c] for c in CLASSES],f1_score(y[test],a,average=None),atol=1e-14))
                expected=json.loads((analysis/'confusion_matrices.json').read_text())[f'{base}_{k}_{arm}'];ck(f'{base}/{k}/{arm} confusion',np.array_equal(expected,confusion_matrix(y[test],a,labels=[0,1,2])))
                preds[arm]=a;allpred[arm][si,test]=a;del m;gc.collect()
            delta=f1_score(y[test],preds['H1'],average='macro')-f1_score(y[test],preds['A1'],average='macro');fold_d.append(delta)
            row=tab[(tab.scope=='paired_fold')&(tab.base_seed.astype(str)==str(base))&(tab.fold.astype(str)==str(k))].iloc[0];ck(f'{base}/{k} paired fold delta',abs(row.macro_f1_difference-delta)<1e-14);ck(f'{base}/{k} discordant predictions',row.discordant_predictions==(preds['H1']!=preds['A1']).sum())
            bundle=json.loads((pair/'bundle.json').read_text());zpath=ROOT/'checkpoints'/bundle['file'];ck(f'{base}/{k} <=8MiB checkpoint',zpath.stat().st_size<=8*1024*1024 and sha(zpath)==bundle['sha256'])
            with zipfile.ZipFile(zpath) as z:
                ck(f'{base}/{k} bundle CRC',z.testzip() is None);prefix=z.namelist()[0].split('/')[0];manifest=json.loads(z.read(prefix+'/PAYLOAD_MANIFEST.json'))
                ck(f'{base}/{k} bundle payload byte readback',all(len(z.read(prefix+'/'+n))==v['bytes'] and hashlib.sha256(z.read(prefix+'/'+n)).hexdigest()==v['sha256'] for n,v in manifest.items()))
            print(json.dumps({'independent_pair_verified':base,'fold':k}),flush=True)
        repdiff.append(float(np.mean(fold_d)))
        for arm in ['H1','A1']:
            ck(f'{base}/{arm} full OOF coverage',allpred[arm][si].min()>=0)
            saved=np.load(analysis/f'{arm}_seed{base}_OOF_predictions.npy');ck(f'{base}/{arm} assembled OOF identity',np.array_equal(saved,allpred[arm][si]))
            r=tab[(tab.scope=='replicate_pooled')&(tab.arm==arm)&(tab.base_seed.astype(str)==str(base))].iloc[0]
            ck(f'{base}/{arm} pooled F1',abs(r.macro_f1-f1_score(y,saved,average='macro'))<1e-14);ck(f'{base}/{arm} pooled accuracy',abs(r.accuracy-accuracy_score(y,saved))<1e-14)
    # Independently reconstruct arm-level fold means, pooled class summaries and seed variability.
    for arm in ['H1','A1']:
        means=[];accuracies=[];recalls=[]
        for si,base in enumerate(BASES):
            fvalues=[f1_score(y[fold==k],allpred[arm][si,fold==k],average='macro') for k in range(5)]
            mean=float(np.mean(fvalues));means.append(mean);accuracies.append(accuracy_score(y,allpred[arm][si]));recalls.append(recall_score(y,allpred[arm][si],average=None))
            rr=tab[(tab.scope=='replicate_unweighted_fold_mean')&(tab.arm==arm)&(tab.base_seed.astype(str)==str(base))].iloc[0]
            ck(f'{base}/{arm} independent fold mean',abs(rr.macro_f1-mean)<1e-14);ck(f'{base}/{arm} fold SD',abs(rr.macro_f1_fold_sd-np.std(fvalues,ddof=1))<1e-14)
        grand=tab[(tab.scope=='mean_of_five_seed_replicates')&(tab.arm==arm)].iloc[0]
        ck(arm+' grand mean F1',abs(grand.macro_f1-np.mean(means))<1e-14);ck(arm+' mean pooled accuracy',abs(grand.accuracy-np.mean(accuracies))<1e-14)
        ck(arm+' seed SD F1',abs(grand.macro_f1_seed_sd-np.std(means,ddof=1))<1e-14);ck(arm+' all mean recalls',np.allclose([grand['recall_'+c] for c in CLASSES],np.mean(recalls,axis=0),atol=1e-14));ck(arm+' recall seed SDs',np.allclose([grand['recall_'+c+'_seed_sd'] for c in CLASSES],np.std(recalls,axis=0,ddof=1),atol=1e-14))
    primary=json.loads((analysis/'primary_attention_result.json').read_text());d=np.array(repdiff);mean=d.mean();sd=d.std(ddof=1);half=student_t.ppf(.975,4)*sd/np.sqrt(5)
    ck('exact50 fits25 pairs',fitcount==50 and paircount==25);ck('primary replicate means',np.allclose(primary['replicate_mean_differences'],d,atol=1e-15));ck('primary mean',abs(primary['mean_difference']-mean)<1e-15);ck('all replicate signs',primary['positive_replicates']==int((d>0).sum()) and primary['negative_replicates']==int((d<0).sum()));ck('replicate t interval',np.allclose(primary['approximate_seed_t_ci95'],[mean-half,mean+half],atol=1e-15))
    boot=np.random.RandomState(20261022).choice(d,size=(4000,5),replace=True).mean(1);ck('seed-bootstrap full exact reconstruction',np.allclose(boot,np.load(analysis/'seed_mean_bootstrap_draws.npy'),atol=1e-15));ck('seed bootstrap quantiles',np.allclose(np.quantile(boot,[.025,.975]),primary['seed_bootstrap_sensitivity_ci95'],atol=1e-15))
    intervals=json.loads((analysis/'component_intervals.json').read_text())
    base=np.repeat(np.load(ROOT/'controls/translation_oof_predictions.npy')[None,:],5,axis=0)
    for label,pa,pb in [('H1_minus_A1',allpred['A1'],allpred['H1']),('H1_minus_C',base,allpred['H1']),('A1_minus_C',base,allpred['A1'])]:
        z=np.load(analysis/f'{label}_component_draws.npz')
        for n in z.files:ck(label+' '+n+' quantile',np.allclose(np.quantile(z[n],[.025,.975]),intervals[label][n+'_ci95'],atol=1e-15))
        # Independently rebuild first16 draws via sklearn, sharing each group draw across all5 models.
        rng=np.random.RandomState(20261020);first=[]
        for k in range(5):
            ids=np.flatnonzero(fold==k);groups,inv=np.unique(g[ids],return_inverse=True);ng=len(groups);w=rng.multinomial(ng,np.full(ng,1/ng),size=4000);vals=[]
            for j in range(16):
                weights=w[j,inv];vals.append(np.mean([f1_score(y[ids],pb[si,ids],sample_weight=weights,average='macro',labels=[0,1,2])-f1_score(y[ids],pa[si,ids],sample_weight=weights,average='macro',labels=[0,1,2]) for si in range(5)]))
            first.append(vals)
        ck(label+' first16 shared-component draws independently reconstructed',np.allclose(np.mean(first,axis=0),z['macro_f1'][:16],atol=1e-14))
    report={'status':'passed','n_checks':len(checks),'checks':checks,'completed_unique_pairs':25,'completed_fits':50,'fresh_checkpoint_readbacks':reloads,'implementation':'separate sklearn arithmetic and interval readbacks in same environment, not external lab','all_original_payloads_preserved':True,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()};write_json(ROOT/'provenance/Pass6_independent_qc.json',report);print(json.dumps({'status':'passed','n_checks':len(checks),'fits':fitcount}))
if __name__=='__main__':run()
