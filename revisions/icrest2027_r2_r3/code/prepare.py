"""Authenticate and unpack the supplied private packet into a separate workspace."""
from pathlib import Path
import argparse, hashlib, json, os, shutil, sys, zipfile
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get('ICREST_INPUT_DIR', ROOT.parent/'work')).resolve()
P2 = WORK/'p2/Dyslexia_Pass2_Checkpoint'
P6 = WORK/'src6/FINAL_Source_Code'
RES = WORK/'results6/FINAL_Results_and_Predictions'
QC = WORK/'qc/FINAL_Private_QC'
SPL = ROOT/'private/splits'
SEEDS = (1042,2042,3042,4042,5042)
SOURCES = ('UPPER_hyphen','lower_underscore','named','numeric','other')
ARMS = ('H1','A1')

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def record(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)

def read(p):
    return json.loads(Path(p).read_text())

def unpack(packet):
    def extract(z, dest):
        with zipfile.ZipFile(z) as archive:
            assert archive.testzip() is None
            for info in archive.infolist():
                assert (dest/info.filename).resolve().is_relative_to(dest.resolve())
            archive.extractall(dest)
    inp = WORK/'input'
    extract(packet,inp)
    for line in (inp/'SHA256SUMS.txt').read_text().splitlines():
        h, name = line.split(maxsplit=1)
        assert digest(inp/name)==h
    assert digest(inp/'01_Original_Checkpoints/Dyslexia_Pass2_Checkpoint.zip')=='f202ce1a7481ba907357878472f9326e65a719f7dc772b54f09137d3220c50ad'
    extract(inp/'01_Original_Checkpoints/Dyslexia_Pass2_Checkpoint.zip',P2.parent)
    extract(inp/'02_Final_Pass6/FINAL_Advisor_Handoff.zip',WORK/'advisor')
    advisor=WORK/'advisor/FINAL_Advisor_Handoff'
    for name,where in [('FINAL_Source_Code.zip',P6.parent),('FINAL_Results_and_Predictions.zip',RES.parent)]:
        extract(advisor/name,where)
    extract(inp/'02_Final_Pass6/FINAL_Private_QC.zip',QC.parent)
    extract(P2/'inputs/v8_experiments_original.zip',WORK/'v8')

def prepare():
    SPL.mkdir(parents=True,exist_ok=True)
    data=P2/'data'
    for line in (P2/'SHA256SUMS.txt').read_text().splitlines():
        h,name=line.split(maxsplit=1)
        assert digest(P2/name)==h
    for base in [P6,RES,QC,WORK/'advisor/FINAL_Advisor_Handoff']:
        for name, spec in read(base/'PAYLOAD_MANIFEST.json').items():
            assert digest(base/name)==spec['sha256']
    lock=read(P6/'provenance/replication_lock.json')
    for name,h in lock['source_sha256'].items():
        assert digest(P6/name)==h
    assert digest(P6/'protocol.json')==lock['protocol_sha256']
    assert list(SEEDS)==read(P6/'protocol.json')['replicate_base_seeds']
    for name in ('subset.csv','X28.npy','y.npy','fold.npy'):
        assert digest(data/name)==lock['immutable_file_sha256']['data/'+name]
        if name!='X28.npy': assert digest(data/name)==digest(RES/'data'/name)
    sys.path.insert(0,str(P2/'src'))
    import pass1_split_guard as guard
    sub=pd.read_csv(data/'subset.csv')
    x=np.load(data/'X28.npy'); y=np.load(data/'y.npy'); folds=np.load(data/'fold.npy')
    guard.validate(sub,y,folds,expected_n=6563)
    identity=pd.read_csv(data/'image_identity_manifest.csv')
    assert np.array_equal(identity.row_id,np.arange(6563)) and np.array_equal(identity.label,y)
    assert np.array_equal(identity.fold,folds) and np.array_equal(identity.group_id,sub.group_id)
    for i,img in enumerate(x):
        assert hashlib.md5(img.tobytes()).hexdigest()==sub.nh[i]==identity.normalized_md5[i]
        assert hashlib.md5(img[:,::-1].tobytes()).hexdigest()==sub.nh_mirror[i]==identity.mirror_md5[i]
    assert np.array_equal(identity.path,'Gambo/'+sub.split+'/'+sub.cls+'/'+sub.file)
    groups=sub.group_id.to_numpy()
    memberships=pd.read_csv(P2/'inputs/pass1/source_holdout_membership.csv')
    rows=[]
    def audit(key,fit,val,test,purged):
        a,b,c=map(lambda ix:set(groups[ix]),(fit,val,test))
        assert not (a&b or a&c or b&c)
        assert np.array_equal(np.sort(np.r_[fit,val,test,purged]),np.arange(6563))
        row={'split':key,'fit':len(fit),'validation':len(val),'test':len(test),'purged':len(purged),'purged_groups':len(set(groups[purged])),'overlap_groups':0}
        for role,ix in [('fit',fit),('validation',val),('test',test)]:
            for label,n in zip(('corrected','normal','reversal'),np.bincount(y[ix],minlength=3)):row[role+'_'+label]=int(n)
        rows.append(row)
    for k in range(5):
        split=P2/f'results/training/translation_fold{k}/sample_indices.npz'
        assert digest(split)==lock['immutable_file_sha256'][f'controls/fold{k}/sample_indices.npz']
        for seed in SEEDS:
            status=read(QC/f'results/seed{seed}/fold{k}/pair_status.json')
            assert status['status']=='pair_complete' and status['membership_sha256']==digest(split) and status['seed']==seed+k
        with np.load(split) as ids:
            assert np.array_equal(ids['test'],np.flatnonzero(folds==k))
            audit(f'F{k}',ids['fit'],ids['validation'],ids['test'],np.array([],int))
        shutil.copyfile(split,SPL/f'F{k}.npz')
    for i,source in enumerate(SOURCES,1):
        key=f'S{i}'
        pool,test,purged=guard.load_partition(memberships,sub,key)
        assert np.array_equal(purged,np.flatnonzero((sub.group!=source)&np.isin(groups,groups[test])))
        tr,va=next(StratifiedGroupKFold(7,shuffle=True,random_state=42).split(pool,y[pool],groups[pool]))
        fit,val=pool[tr],pool[va]
        audit(key,fit,val,test,purged)
        np.savez_compressed(SPL/f'{key}.npz',fit=fit,validation=val,test=test,purged_source_rows=purged)
    for arm in ARMS:
        for seed in SEEDS:
            base=RES/'analysis'/f'{arm}_seed{seed}_OOF'
            prob=np.load(str(base)+'_probabilities.npy');pred=np.load(str(base)+'_predictions.npy')
            assert prob.shape==(6563,3) and np.allclose(prob.sum(1),1) and np.array_equal(pred,prob.argmax(1))
    (ROOT/'tables').mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(ROOT/'tables/partition_audit.csv',index=False)
    config={'R2':{'sources':dict(zip([f'S{i}' for i in range(1,6)],SOURCES)),'seed':42,'architecture':'new translated CNN per guarded source, shared by both frozen-backbone branches','validation':'first SGKF7 shuffled seed42 on retained pool'},
      'R3':{'seeds':list(SEEDS),'actual_seed':'base + zero-based fold','folds':list(range(5)),'reference':'translated reference CNN, reset initialization and training RNG per run','historical_branches':'fixed Pass2 translated CNN per fold, varied branch RNG only'},
      'training':{'batch':64,'epochs':40,'patience':6,'start_from_epoch':5,'criterion':'minimum validation loss from epoch 6, restored','adam_lr':0.001,'branch_clipnorm':1,'training_only_crop_free_shift':2,'one_fit_seconds_guard':600,'budget_failure':'save as incomplete; retry on suitable hardware with same scientific settings'},
      'analysis':{'seed_accuracy':'pooled out-of-fold accuracy','f1':'unweighted mean fold macro F1 (all 3 classes)','R2_f1':'separate full-three and present-label F1, 0 if denominator zero; undefined precision/recall blank','CI':'4000 paired group resamples within fold, shared across models and seeds; conditional on fits; repeat-seed SD/paired effects separately','bootstrap_seed':20261020},
      'input_hashes':{n:digest(data/n) for n in ('subset.csv','X28.npy','y.npy','fold.npy','image_identity_manifest.csv')},
      'split_hashes':{p.stem:digest(p) for p in sorted(SPL.glob('*.npz'))},'pass6_protocol_sha256':digest(P6/'protocol.json'),'pass6_source_sha256':lock['source_sha256'],
      'original_loso_sha256':digest(WORK/'v8/v8_experiments/loso.py'),'membership_sha256':digest(P2/'inputs/pass1/source_holdout_membership.csv')}
    cfg=ROOT/'config/protocol.json'
    if cfg.exists():assert read(cfg)==config,'Prior protocol identity differs'
    record(cfg,config)
    print(pd.DataFrame(rows).to_string(index=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--packet',type=Path)
    a=p.parse_args()
    if a.packet:unpack(a.packet)
    prepare()
