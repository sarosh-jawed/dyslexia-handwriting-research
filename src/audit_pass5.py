"""Read-only reconstruction audit of authenticated original Pass5 payloads."""
from common import *
from hybrid import build
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix,recall_score
import datetime,platform,time
REF=ROOT/'reference'
def bn_sha(m):return hashlib.sha256(b''.join(v.numpy().tobytes() for v in m.features.weights if 'moving_' in v.path)).hexdigest()
def gradient_probe(seed=1042):
    x,y,fold,s=load_data();ids=get_indices(0)['fit'][:16];records=[]
    initials=[]
    for arm in ['H1','A1']:
        tf.keras.backend.clear_session();m=build(0,arm=='H1',seed)
        initials.append(weight_sha(m));cnn=m.frozen_sha();bn=bn_sha(m)
        with tf.GradientTape() as tape:
            p=m(x[ids],training=True);loss=tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(y[ids],p))+tf.add_n(m.losses)
        grad=tape.gradient(loss,m.trainable_weights)
        assert all(g is not None and np.isfinite(g.numpy()).all() for g in grad)
        att=[g for v,g in zip(m.trainable_weights,grad) if 'self_attention' in v.path]
        norm=float(tf.linalg.global_norm(att));assert (norm>0 if arm=='H1' else norm==0)
        frozen_ids={id(v) for v in m.features.weights+m.original_head.weights}
        assert not any(id(v) in frozen_ids for v in m.trainable_weights)
        m.optimizer.apply_gradients(zip(grad,m.trainable_weights))
        assert cnn==m.frozen_sha() and bn==bn_sha(m)
        records.append({'arm':arm,'seed':seed,'loss':float(loss),'attention_gradient_L2':norm,'all_gradients_finite':True,'CNN_and_BatchNorm_unchanged':True})
    assert initials[0]==initials[1]
    return {'initial_common_weights_sha256':initials[0],'records':records,'matched_initialization':True}
def run():
    x,y,f,s=load_data();g=s.group_id.to_numpy();assert len(y)==6563 and len(np.unique(g))==5568
    assert np.array_equal(s.cls.map({'Corrected':0,'Normal':1,'Reversal':2}),y)
    expected=json.loads((REF/'SOURCE_AND_FILE_MANIFEST.json').read_text());assert len(expected)==302
    assert all((REF/r['path']).stat().st_size==r['bytes'] and sha(REF/r['path'])==r['sha256'] for r in expected)
    checks=[];metrics={};preds={n:np.full((6563,3),np.nan,np.float32) for n in ['C','H1','A1','H1_matched','A1_matched','H1_gate_off','H1_attention_off']}
    for k in range(5):
        ids=get_indices(k);assert np.array_equal(ids['test'],np.flatnonzero(f==k))
        assert np.array_equal(np.sort(np.concatenate(list(ids.values()))),np.arange(6563))
        for a,b in [('fit','validation'),('fit','test'),('validation','test')]:assert not set(g[ids[a]])&set(g[ids[b]])
        core,_=load_core(k);cp=batched(core,x[ids['test']]);cq=np.load(REF/'controls'/f'fold{k}/probabilities.npy')
        assert np.allclose(cp,cq,atol=1e-6,rtol=1e-5) and np.array_equal(cp.argmax(1),cq.argmax(1));preds['C'][ids['test']]=cp
        checks.append({'arm':'C','fold':k,'restored_probability_max_abs_error':float(abs(cp-cq).max()),'labels_identical':True})
        for arm in ['H1','A1','H1_matched','A1_matched']:
            tf.keras.backend.clear_session();m=build(k,arm not in ['A1','A1_matched']);p=REF/'results'/arm/f'fold{k}'
            status=json.loads((p/'status.json').read_text());assert weight_sha(m)==status['initial_weights_sha256']
            assert sha(p/'weights.npz')==status['weights_sha256']
            before=[a.copy() for a in m.attention.get_weights()]
            with np.load(p/'weights.npz',allow_pickle=False) as z:m.set_weights([z[f'arr_{i}'] for i in range(len(z.files))])
            assert m.frozen_sha()==status['frozen_sha256'];assert m.count_params()==878375
            delta=float(np.sqrt(sum(np.square(a-b).sum() for a,b in zip(before,m.attention.get_weights()))))
            assert (delta==0 if arm in ['A1','A1_matched'] else delta>0)
            q=batched(m,x[ids['test']]);saved=np.load(REF/'results/evaluation'/f'{arm}_oof_probabilities.npy')[ids['test']]
            assert np.allclose(q,saved,atol=1e-6,rtol=1e-5) and np.array_equal(q.argmax(1),saved.argmax(1))
            preds[arm][ids['test']]=q
            checks.append({'arm':arm,'fold':k,'restored_probability_max_abs_error':float(abs(q-saved).max()),'labels_identical':True,'initial_weights_match':True,'frozen_CNN_match':True,'attention_weight_L2_change':delta})
            if arm=='H1':
                for name,kw in [('H1_gate_off',{'gate_off':True}),('H1_attention_off',{'attention_off':True})]:
                    q=batched(m,x[ids['test']],**kw);saved=np.load(REF/'results/evaluation'/f'{name}_oof_probabilities.npy')[ids['test']]
                    assert np.allclose(q,saved,atol=1e-6,rtol=1e-5) and np.array_equal(q.argmax(1),saved.argmax(1));preds[name][ids['test']]=q
        print(json.dumps({'Pass5_original_fold_restored':k,'all_saved_labels_match':True}),flush=True)
    for arm,p in preds.items():
        assert np.isfinite(p).all();a=p.argmax(1)
        metrics[arm]={'n':6563,'correct':int((a==y).sum()),'pooled_accuracy':float(accuracy_score(y,a)),'pooled_macro_f1':float(f1_score(y,a,average='macro')),'mean_fold_macro_f1':float(np.mean([f1_score(y[f==k],a[f==k],average='macro') for k in range(5)])),'confusion':confusion_matrix(y,a).tolist(),'recalls':recall_score(y,a,average=None).tolist()}
    assert metrics['C']['correct']==5917 and metrics['H1']['correct']==6005 and metrics['A1']['correct']==6000
    probe=gradient_probe();result={'status':'passed','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'implementation':'Separate read-only checkpoint reconstruction and sklearn metrics; same execution environment, not an external lab','all_302_original_payloads_byte_identical':True,'original_source_default_seed_reproduction':True,'restoration':checks,'metrics':metrics,'gradient_probe':probe,'python':platform.python_version(),'tensorflow':tf.__version__,'CPU':[l.strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')][0],'GPUs':[str(v) for v in tf.config.list_physical_devices('GPU')]}
    write_json(ROOT/'provenance/Pass5_complete_model_audit.json',result);print(json.dumps({'status':'passed','verified_H1_accuracy':metrics['H1']['pooled_accuracy'],'gradient_probe':probe},indent=2))
if __name__=='__main__':run()
