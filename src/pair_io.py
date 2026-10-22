"""Compact inference-complete branch state plus authentic fixed CNN state."""
from common import *
from hybrid import build
import platform,datetime

def environment():
    return {'CPU':[s.strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')][0],'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'Python':platform.python_version(),'TensorFlow':tf.__version__,'Keras':tf.keras.__version__,'NumPy':np.__version__,'OpenCV':cv2.__version__,'CPU_quota':Path('/sys/fs/cgroup/cpu.max').read_text().strip(),'threads':8,'deterministic_ops':True}
def bn_sha(m):return hashlib.sha256(b''.join(v.numpy().tobytes() for v in m.features.weights if 'moving_' in v.path)).hexdigest()
def save_branch(m,path):
    np.savez_compressed(path,*[v.numpy() for v in m.trainable_weights])
    return {'format':'ordered trainable branch arrays; frozen CNN separately byte-authenticated','sha256':sha(path),'tensors':[{'index':i,'path':v.path,'shape':list(v.shape)} for i,v in enumerate(m.trainable_weights)],'full_weight_sha256':weight_sha(m)}
def restore(fold,seed,arm,path,expected=None):
    tf.keras.backend.clear_session();m=build(fold,arm=='H1',seed)
    with np.load(path,allow_pickle=False) as z:
        assert len(z.files)==len(m.trainable_weights)
        for i,v in enumerate(m.trainable_weights):
            a=z[f'arr_{i}'];assert tuple(a.shape)==tuple(v.shape);v.assign(a)
    if expected is not None:assert weight_sha(m)==expected
    return m
