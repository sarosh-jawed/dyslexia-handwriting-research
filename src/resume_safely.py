"""Preserve incomplete-pair logs, then run only remaining pairs; no seed changes."""
from pathlib import Path
import json,shutil,datetime,subprocess,sys,hashlib,zipfile
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
    for base in [1042,2042,3042,4042,5042]:
        for k in range(5):
            pair=ROOT/'results'/f'seed{base}'/f'fold{k}'
            s=pair/'pair_status.json'
            if s.exists() and json.loads(s.read_text()).get('status')=='pair_complete':
                descriptor=pair/'bundle.json';valid=False
                if descriptor.exists():
                    b=json.loads(descriptor.read_text());z=ROOT/'checkpoints'/b['file']
                    if z.exists() and hashlib.sha256(z.read_bytes()).hexdigest()==b['sha256']:
                        with zipfile.ZipFile(z) as archive:valid=archive.testzip() is None
                if not valid:
                    # Both fits and arrays survived; recover only their container.
                    for arm in ['H1','A1']:
                        status=json.loads((pair/arm/'status.json').read_text());assert status['status']=='fit_complete'
                        assert hashlib.sha256((pair/arm/'branch_weights.npz').read_bytes()).hexdigest()==status['checkpoint']['sha256']
                    from pair_train import bundle,verify_lock
                    verify_lock();b=bundle(pair,base,k);descriptor.write_text(json.dumps(b,indent=2)+'\n')
                    print('Recovered checkpoint container without rerunning fits:',base,k)
            if pair.exists() and (not s.exists() or json.loads(s.read_text()).get('status')!='pair_complete'):
                log=ROOT/'provenance'/f'run_seed{base}_fold{k}.log'
                if log.exists():
                    target=ROOT/'provenance/interrupted_log_copies'/datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S');target.mkdir(parents=True,exist_ok=True);shutil.copy2(log,target/log.name)
    # Append controller events. The controller itself preserves incomplete model dirs.
    with (ROOT/'provenance/replication_controller.log').open('a') as log:
        result=subprocess.run([sys.executable,str(ROOT/'src/run_replication.py'),'--no-persistent-save'],stdout=log,stderr=subprocess.STDOUT)
    sys.exit(result.returncode)
