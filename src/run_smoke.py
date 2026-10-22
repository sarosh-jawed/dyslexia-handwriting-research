"""Run data/model tests plus the locked disposable paired smoke."""
from pathlib import Path
import json,subprocess,sys,hashlib
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
    log=ROOT/'provenance/reproduction_tests.log'
    with log.open('w') as f:r=subprocess.run([sys.executable,'-m','unittest','discover','-s',str(ROOT/'tests'),'-v'],stdout=f,stderr=subprocess.STDOUT)
    assert r.returncode==0,'Tests failed; inspect '+str(log)
    with (ROOT/'provenance/paired_smoke.log').open('w') as f:r=subprocess.run([sys.executable,str(ROOT/'src/pair_train.py'),'--base','1042','--fold','0','--smoke'],stdout=f,stderr=subprocess.STDOUT)
    assert r.returncode==0,'Paired smoke failed'
    status=json.loads((ROOT/'smoke/seed1042/fold0/pair_status.json').read_text());assert status['status']=='smoke_passed' and status['same_runtime_for_both_arms']
    assert status['fits'][0]['initial_weights_sha256']==status['fits'][1]['initial_weights_sha256']
    discarded=[]
    for p in (ROOT/'smoke').rglob('*.npz'):
        if p.name in ['branch_weights.npz','progress_branch.npz']:
            discarded.append({'path':str(p.relative_to(ROOT)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()});p.unlink()
    (ROOT/'provenance/paired_smoke_qc.json').write_text(json.dumps({'status':'passed','outer_predictions':False,'fits':status,'tests_log':str(log.name),'discarded_smoke_weights':discarded},indent=2)+'\n')
    print('Tests and paired two-epoch smoke passed. Full fitting starts separately.')
