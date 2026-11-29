"""Run one process per fit, using only authenticated, held-source-safe inputs."""
import argparse, gc, hashlib, json, os, platform, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from prepare import ROOT, WORK, P2, P6, SPL, SEEDS, ARMS, digest, read, record

RUNS=ROOT/'private/jobs'
CFG=ROOT/'config/protocol.json'
def joblist():
    for i in range(1,6):
        for model in ('CNN',*ARMS):yield f'S{i}',42,model
    for base in SEEDS:
        for k in range(5):yield f'F{k}',base+k,'CNN'

def name(key,seed,model,smoke=False):
    return ('smoke_' if smoke else '')+f'{key}_{seed}_{model}'

def signature(key,seed,model,smoke):
    config=read(CFG)
    assert digest(SPL/f'{key}.npz')==config['split_hashes'][key]
    for n,h in config['input_hashes'].items():assert digest(P2/'data'/n)==h
    for n in ('src/cnn_reference.py','src/hybrid.py','src/common.py'):
        assert digest(P6/n)==config['pass6_source_sha256'][n]
    sig={'split':key,'seed':seed,'model':model,'smoke':smoke,'config_sha256':digest(CFG),
         'split_sha256':config['split_hashes'][key],'runner_sha256':digest(__file__)}
    if model!='CNN':
        backbone=RUNS/name(key,seed,'CNN',smoke)
        meta=validate(backbone,signature(key,seed,'CNN',smoke))
        sig['backbone_sha256']=meta['files']['weights.npz']
    return sig

def validate(out,sig):
    status=read(out/'complete.json')
    assert status['identity']==sig and status['completed']
    for f,h in status['files'].items():assert digest(out/f)==h
    return status

def fit(key,seed,arm,smoke=False):
    sig=signature(key,seed,arm,smoke)
    out=RUNS/name(key,seed,arm,smoke)
    if (out/'complete.json').exists():
        validate(out,sig); return
    if out.exists():
        archive=ROOT/'private/attempts'/f'{out.name}_{time.time_ns()}'
        archive.parent.mkdir(parents=True,exist_ok=True);out.rename(archive)
    out.mkdir(parents=True)
    sys.path.insert(0,str(P6/'src'))
    from common import tf,cv2,weight_sha,batched
    from cnn_reference import build_model
    import hybrid
    env={'tensorflow':tf.__version__,'keras':tf.keras.__version__,'numpy':np.__version__,'opencv':cv2.__version__,'python':platform.python_version(),'intra_threads':tf.config.threading.get_intra_op_parallelism_threads(),'devices':[d.name for d in tf.config.list_physical_devices()]}
    record(out/'started.json',{'identity':sig,'environment':env,'utc':datetime.now(timezone.utc).isoformat()})
    ids=np.load(SPL/f'{key}.npz');fitids=ids['fit'];val=ids['validation'];test=ids['test']
    if smoke:fitids,val=fitids[:256],val[:64]
    y=np.load(P2/'data/y.npy')
    x=np.stack([cv2.resize(a,(64,64),interpolation=cv2.INTER_LINEAR).astype(np.float32)/255 for a in np.load(P2/'data/X28.npy')])[...,None]
    tf.keras.backend.clear_session()
    if arm=='CNN':
        m,initial=build_model(True,seed)
        core=m.layers[-1]
        frozen=None
    else:
        backing=RUNS/name(key,seed,'CNN',smoke)/'weights.npz'
        # Bind the original hybrid constructor to this source's freshly trained CNN.
        # It must never access an ordinary outer-fold checkpoint.
        def load_source(source_index):
            assert source_index==int(key[1:])-1 and key.startswith('S')
            core,init=build_model(False,seed)
            with np.load(backing) as z:core.set_weights([z[f'arr_{i}'] for i in range(len(z.files))])
            core.trainable=False
            return core,init
        hybrid.load_core=load_source
        m=hybrid.build(int(key[1:])-1,arm=='H1',seed)
        initial=weight_sha(m);frozen=m.frozen_sha()
        assert frozen==read(backing.parent/'complete.json')['core_weight_sha256']
        attention=[a.copy() for a in m.attention.get_weights()]
    history=[]; started=time.monotonic()
    class Logger(tf.keras.callbacks.Callback):
        exhausted=False
        def on_epoch_end(self,epoch,logs=None):
            row={'epoch':epoch+1,**{k:float(v) for k,v in logs.items()},'seconds':time.monotonic()-started}
            assert all(np.isfinite(v) for v in row.values())
            history.append(row);record(out/'history.json',history)
            print(out.name,'epoch',epoch+1,'seconds',round(row['seconds'],1),flush=True)
            if row['seconds']>read(CFG)['training']['one_fit_seconds_guard']:
                self.exhausted=True;self.model.stop_training=True
    watch=Logger()
    early=tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=6,start_from_epoch=5,restore_best_weights=True)
    m.fit(x[fitids],y[fitids],validation_data=(x[val],y[val]),epochs=2 if smoke else 40,batch_size=64,callbacks=[early,watch],verbose=0)
    if watch.exhausted:raise TimeoutError('Historical 600-second guard reached before fit acceptance')
    summary={'identity':sig,'completed':True,'epochs':len(history),'selected_epoch':None if smoke else int(early.best_epoch)+1,
       'initial_weight_sha256':initial,'frozen_before':frozen,'seconds':time.monotonic()-started,'parameters':m.count_params(),
       'trainable_parameters':sum(int(np.prod(v.shape)) for v in m.trainable_weights),'fit_n':len(fitids),'validation_n':len(val)}
    if not smoke:assert summary['selected_epoch']==6+int(np.argmin([r['val_loss'] for r in history[5:]]))
    if arm=='CNN':
        arrays=core.get_weights();summary['core_weight_sha256']=hashlib.sha256(b''.join(v.tobytes() for v in arrays)).hexdigest()
    else:
        assert frozen==m.frozen_sha()
        assert any(not np.array_equal(a,b) for a,b in zip(attention,m.attention.get_weights()))==(arm=='H1')
        arrays=[v.numpy() for v in m.trainable_weights];summary['frozen_after']=m.frozen_sha()
        if arm=='A1':assert initial==read((RUNS/name(key,seed,'H1',smoke))/'complete.json')['initial_weight_sha256']
    np.savez_compressed(out/'weights.npz',*arrays)
    # Smoke never predicts test rows. Source backbones are intermediates only.
    rows=val if smoke or (key.startswith('S') and arm=='CNN') else test
    probs=batched(m,x[rows]);assert np.all(np.isfinite(probs)) and np.allclose(probs.sum(1),1,atol=1e-6)
    np.savez_compressed(out/'predictions.npz',row_id=rows,truth=y[rows],prediction=probs.argmax(1),probability=probs)
    summary['prediction_partition']='validation' if smoke or (key.startswith('S') and arm=='CNN') else 'test'
    summary['files']={p.name:digest(p) for p in sorted(out.iterdir()) if p.is_file()}
    record(out/'complete.json',summary)

def grid():
    for smoke,jobs in [(True,[('S1',42,arm) for arm in ('CNN',*ARMS)]),(False,list(joblist()))]:
        for key,seed,arm in jobs:
            out=RUNS/name(key,seed,arm,smoke)
            sig=signature(key,seed,arm,smoke)
            if (out/'complete.json').exists():validate(out,sig);continue
            subprocess.run([sys.executable,__file__,'--job',key,str(seed),arm]+(['--smoke'] if smoke else []),check=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--job',nargs=3,metavar=('SPLIT','SEED','ARM'));parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if args.job:fit(args.job[0],int(args.job[1]),args.job[2],args.smoke)
    else:grid()
