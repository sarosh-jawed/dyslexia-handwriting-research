"""Independently rebuild each new model from saved tensors and replay its evaluation rows."""
import sys, hashlib, gc
import numpy as np
from prepare import ROOT, P2, P6, SPL, read, record
sys.path.insert(0,str(P6/'src'))
from common import tf, cv2
from cnn_reference import build_model
import hybrid

def restore_arrays(path):
    with np.load(path) as z:return [z[f'arr_{i}'] for i in range(len(z.files))]
def main():
    x=np.stack([cv2.resize(img,(64,64),interpolation=cv2.INTER_LINEAR).astype('float32')/255 for img in np.load(P2/'data/X28.npy')])[...,None]
    out=[]
    for p in sorted((ROOT/'private/jobs').glob('*/complete.json')):
        if p.parent.name.startswith('smoke_'):continue
        s=read(p);sig=s['identity'];seed=sig['seed'];key=sig['split'];arm=sig['model']
        tf.keras.backend.clear_session();base_dir=p.parent
        if arm=='CNN':
            model,_=build_model(False,seed)
            model.set_weights(restore_arrays(base_dir/'weights.npz'))
        else:
            cnn_dir=base_dir.with_name(f'{key}_{seed}_CNN')
            def loader(k):
                assert k==int(key[1:])-1
                core,ini=build_model(False,seed);core.set_weights(restore_arrays(cnn_dir/'weights.npz'));core.trainable=False;return core,ini
            hybrid.load_core=loader
            model=hybrid.build(int(key[1:])-1,arm=='H1',seed)
            vals=restore_arrays(base_dir/'weights.npz')
            assert len(vals)==len(model.trainable_weights)
            for v,a in zip(model.trainable_weights,vals,strict=True):v.assign(a)
            assert model.frozen_sha()==s['frozen_before']
        z=np.load(base_dir/'predictions.npz');indices=z['row_id'];parts=[]
        for batch in range(0,len(indices),256):parts.append(model(x[indices[batch:batch+256]],training=False).numpy())
        rerun=np.concatenate(parts);delta=float(np.max(abs(rerun-z['probability'])))
        assert np.array_equal(rerun.argmax(1),z['prediction']) and np.allclose(rerun,z['probability'],rtol=1e-5,atol=1e-6)
        out.append({'job':base_dir.name,'partition':s['prediction_partition'],'rows':len(indices),'max_abs_prob_error':delta,'label_mismatches':0})
        del model;gc.collect()
    record(ROOT/'qa/weight_replay.json',out)
if __name__=='__main__':main()
