import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
os.environ['OMP_NUM_THREADS']='8'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['TF_NUM_INTRAOP_THREADS']='8'
os.environ['TF_NUM_INTEROP_THREADS']='1'
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(8)
tf.config.threading.set_inter_op_parallelism_threads(1)
tf.config.experimental.enable_op_determinism()
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def weight_sha(model):return hashlib.sha256(b''.join(a.tobytes() for a in model.get_weights())).hexdigest()
def write_json(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,indent=2)+'\n')
def load_data():
    c=json.loads((ROOT/'provenance/pass2_config.json').read_text())
    for n,h in c['fixed_file_sha256'].items():
        if sha(ROOT/'data'/n)!=h:raise ValueError('Input hash changed: '+n)
    x=np.stack([cv2.resize(a,(64,64),interpolation=cv2.INTER_LINEAR).astype(np.float32)/255 for a in np.load(ROOT/'data/X28.npy')])[...,None]
    return x,np.load(ROOT/'data/y.npy'),np.load(ROOT/'data/fold.npy'),pd.read_csv(ROOT/'data/subset.csv')
def get_indices(k):
    with np.load(ROOT/'controls'/f'fold{k}/sample_indices.npz') as z:return {n:z[n] for n in z.files}
def load_core(k):
    from cnn_reference import build_model
    core,initial=build_model(False,42+k)
    z=np.load(ROOT/'controls'/f'fold{k}/restored_model_weights.npz',allow_pickle=False)
    core.set_weights([z[f'arr_{i}'] for i in range(len(z.files))]);core.trainable=False
    return core,initial
def batched(model,x,batch=256,**kw):
    return np.concatenate([model(x[i:i+batch],training=False,**kw).numpy() for i in range(0,len(x),batch)])
