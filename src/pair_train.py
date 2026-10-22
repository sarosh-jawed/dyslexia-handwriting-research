"""One fixed, hardware-consistent H1/A1 seed-fold pair; no metric selection."""
from common import *
from hybrid import build
from pair_io import environment,bn_sha,save_branch,restore
import argparse,time,gc,datetime,zipfile,shutil,sys

def verify_lock():
    p=ROOT/'provenance/replication_lock.json';lock=json.loads(p.read_text())
    assert sha(ROOT/'protocol.json')==lock['protocol_sha256']
    for n,h in lock['source_sha256'].items():assert sha(ROOT/n)==h,'Training source changed: '+n
    for n,h in lock['immutable_file_sha256'].items():assert sha(ROOT/n)==h,'Frozen input changed: '+n
    assert json.loads((ROOT/'provenance/Pass5_complete_model_audit.json').read_text())['status']=='passed'
    return json.loads((ROOT/'protocol.json').read_text())

def probe(fold,seed,arm,x,y):
    tf.keras.backend.clear_session();m=build(fold,arm=='H1',seed)
    initial=weight_sha(m);frozen=m.frozen_sha();bn=bn_sha(m)
    with tf.GradientTape() as tape:
        pp=m(x,training=True);loss=tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(y,pp))+tf.add_n(m.losses)
    grads=tape.gradient(loss,m.trainable_weights)
    assert all(g is not None and np.isfinite(g.numpy()).all() for g in grads)
    att=[g for v,g in zip(m.trainable_weights,grads) if 'self_attention' in v.path]
    norm=float(tf.linalg.global_norm(att));assert (norm>0 if arm=='H1' else norm==0)
    m.optimizer.apply_gradients(zip(grads,m.trainable_weights));assert frozen==m.frozen_sha() and bn==bn_sha(m)
    del m;gc.collect()
    return {'attention_gradient_L2':norm,'all_branch_gradients_finite':True,'frozen_CNN_and_BatchNorm_after_step':True,'initial_weights_sha256':initial}

def train_arm(out,fold,seed,arm,x,y,ids,smoke=False):
    out.mkdir(parents=True,exist_ok=False)
    fit,val=ids['fit'],ids['validation']
    if smoke:fit,val=fit[:256],val[:64]
    gradient=probe(fold,seed,arm,x[fit[:16]],y[fit[:16]])
    # Discard probe state and rebuild. Common seeds and all RNG streams restart.
    tf.keras.backend.clear_session();m=build(fold,arm=='H1',seed)
    initial=weight_sha(m);assert initial==gradient['initial_weights_sha256']
    frozen=m.frozen_sha();bn=bn_sha(m);att=[a.copy() for a in m.attention.get_weights()]
    history=[];start=time.monotonic();cpu=time.process_time()
    write_json(out/'status.json',{'status':'fitting','arm':arm,'fold':fold,'seed':seed,'environment':environment(),'initial_weights_sha256':initial})
    class Recorder(tf.keras.callbacks.Callback):
        budget=False
        def on_epoch_end(self,epoch,logs=None):
            row={'epoch':epoch+1,**{k:float(v) for k,v in logs.items()},'gate':float(tf.sigmoid(m.gate_logit)),'elapsed_seconds':time.monotonic()-start}
            assert all(np.isfinite(v) for v in row.values())
            history.append(row);write_json(out/'history.json',history)
            if epoch%5==0:save_branch(m,out/'progress_branch.npz')
            print(json.dumps({'arm':arm,'fold':fold,'seed':seed,**row}),flush=True)
            if time.monotonic()-start>600:self.budget=True;self.model.stop_training=True
    rec=Recorder();es=tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=6,start_from_epoch=5,restore_best_weights=True)
    m.fit(x[fit],y[fit],validation_data=(x[val],y[val]),epochs=2 if smoke else 40,batch_size=64,callbacks=[es,rec],verbose=0)
    elapsed=time.monotonic()-start;cpu_used=time.process_time()-cpu
    assert not rec.budget,'Fit exceeded locked 600-second bound; preserve partial attempt'
    assert m.frozen_sha()==frozen and bn_sha(m)==bn
    achange=float(np.sqrt(sum(np.square(a-b).sum() for a,b in zip(att,m.attention.get_weights()))))
    assert (achange>0 if arm=='H1' else achange==0)
    descriptor=save_branch(m,out/'branch_weights.npz')
    validation=batched(m,x[val]);np.save(out/'validation_probabilities.npy',validation)
    status={'status':'fit_complete','arm':arm,'fold':fold,'seed':seed,'fit_seconds':elapsed,'cpu_process_seconds':cpu_used,'epochs':len(history),'selected_epoch':len(history) if smoke else int(es.best_epoch)+1,'initial_weights_sha256':initial,'full_final_weights_sha256':weight_sha(m),'frozen_sha256':frozen,'BN_sha256':bn,'CNN_and_BN_unchanged':True,'attention_weight_change_L2':achange,'gradient_probe':gradient,'params':m.count_params(),'trainable_branch_params':int(sum(np.prod(v.shape) for v in m.trainable_weights)),'active_branch_params':int(sum(np.prod(v.shape) for v in m.trainable_weights))- (0 if arm=='H1' else int(sum(np.prod(v.shape) for v in m.attention.weights+m.ln1.weights))),'gate':float(tf.sigmoid(m.gate_logit)),'checkpoint':descriptor,'environment':environment(),'n_fit':len(fit),'n_validation':len(val),'outer_prediction_during_fit':False,'protocol_sha256':sha(ROOT/'protocol.json')}
    write_json(out/'status.json',status);del m;gc.collect()
    fresh=restore(fold,seed,arm,out/'branch_weights.npz',status['full_final_weights_sha256'])
    repeated=batched(fresh,x[val]);assert np.array_equal(repeated,validation),'Fresh checkpoint validation probabilities differ'
    status['reload_validation_max_abs_error']=float(abs(repeated-validation).max());write_json(out/'status.json',status)
    del fresh;gc.collect();return status

def bundle(pair,base,fold):
    target=ROOT/'checkpoints'/f'Pass6_Pair_S{base}_F{fold}.zip';prefix=f'Pass6_Pair_S{base}_F{fold}'
    files={}
    for p in pair.rglob('*'):
        if p.is_file() and p.name!='progress_branch.npz':files[str(p.relative_to(pair))]=p
    for name in ['common.py','cnn_reference.py','hybrid.py','pair_io.py','replay_pair.py','pair_train.py']:
        files['src/'+name]=ROOT/'src'/name
    for name in ['restored_model_weights.npz','sample_indices.npz']:files[f'controls/fold{fold}/'+name]=ROOT/'controls'/f'fold{fold}'/name
    files['requirements.txt']=ROOT/'requirements.txt';files['protocol.json']=ROOT/'protocol.json';files['provenance/pass2_config.json']=ROOT/'provenance/pass2_config.json'
    table={n:{'bytes':p.stat().st_size,'sha256':sha(p)} for n,p in files.items()}
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,p in files.items():z.write(p,str(Path(prefix)/name))
        z.writestr(str(Path(prefix)/'PAYLOAD_MANIFEST.json'),json.dumps(table,indent=2)+'\n')
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        for n,p in files.items():assert hashlib.sha256(z.read(str(Path(prefix)/n))).hexdigest()==sha(p)
    assert target.stat().st_size<=8*1024*1024,'Pair bundle exceeds delivery limit'
    return {'file':target.name,'bytes':target.stat().st_size,'sha256':sha(target),'CRC_and_payload_readback':'passed'}

def run(base,fold,smoke=False):
    config=verify_lock() if not smoke else json.loads((ROOT/'protocol.json').read_text())
    assert base in config['replicate_base_seeds'] and fold in range(5)
    seed=base+fold;pair=ROOT/('smoke' if smoke else 'results')/f'seed{base}'/f'fold{fold}'
    if pair.exists():raise FileExistsError('Pair already exists; controller verifies or preserves interrupted pair explicitly')
    pair.mkdir(parents=True);env=environment();started=datetime.datetime.now(datetime.timezone.utc).isoformat()
    x,y,f,s=load_data();ids=get_indices(fold);np.savez_compressed(pair/'sample_indices.npz',**ids)
    records=[]
    for arm in ['H1','A1']:
        assert environment()==env,'Hardware/runtime changed within pair'
        records.append(train_arm(pair/arm,fold,seed,arm,x,y,ids,smoke))
    assert records[0]['initial_weights_sha256']==records[1]['initial_weights_sha256']
    assert records[0]['BN_sha256']==records[1]['BN_sha256'] and records[0]['frozen_sha256']==records[1]['frozen_sha256']
    if not smoke:
        for arm,status in zip(['H1','A1'],records):
            m=restore(fold,seed,arm,pair/arm/'branch_weights.npz',status['full_final_weights_sha256'])
            probability=batched(m,x[ids['test']]);assert np.isfinite(probability).all() and np.allclose(probability.sum(1),1,atol=1e-6)
            np.save(pair/arm/'test_probabilities.npy',probability);np.save(pair/arm/'test_predictions.npy',probability.argmax(1))
            if arm=='H1':
                off=batched(m,x[ids['test']],gate_off=True);saved=np.load(ROOT/'controls'/f'fold{fold}/probabilities.npy')
                assert np.allclose(off,saved,atol=1e-6,rtol=1e-5) and np.array_equal(off.argmax(1),saved.argmax(1))
            del m;gc.collect()
    done={'status':'smoke_passed' if smoke else 'pair_complete','base_seed':base,'seed':seed,'fold':fold,'environment':env,'started_utc':started,'completed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'matched_initialization_sha256':records[0]['initial_weights_sha256'],'same_runtime_for_both_arms':True,'fits':records,'protocol_sha256':sha(ROOT/'protocol.json'),'test_metrics_used_for_selection':False,'membership_sha256':sha(pair/'sample_indices.npz')}
    write_json(pair/'pair_status.json',done)
    if not smoke:
        b=bundle(pair,base,fold);write_json(pair/'bundle.json',b);print(json.dumps({'pair_complete':True,'base_seed':base,'fold':fold,'checkpoint':b}),flush=True)
    return done
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',type=int,required=True);p.add_argument('--fold',type=int,required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args();run(a.base,a.fold,a.smoke)
