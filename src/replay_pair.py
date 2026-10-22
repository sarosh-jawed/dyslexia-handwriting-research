"""Restore either compact paired checkpoint for any normalized 64x64 array."""
from common import *
from pair_io import restore
import argparse
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=['H1','A1'],required=True);p.add_argument('--input64',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    status=json.loads((ROOT/'pair_status.json').read_text());r=json.loads((ROOT/a.arm/'status.json').read_text())
    assert sha(ROOT/a.arm/'branch_weights.npz')==r['checkpoint']['sha256']
    m=restore(status['fold'],status['seed'],a.arm,ROOT/a.arm/'branch_weights.npz',r['full_final_weights_sha256'])
    x=np.load(a.input64,allow_pickle=False)
    if x.ndim==3:x=x[...,None]
    assert x.ndim==4 and x.shape[1:]==(64,64,1) and np.isfinite(x).all() and x.min()>=0 and x.max()<=1
    np.save(a.output,batched(m,x.astype(np.float32)))
