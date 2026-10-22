"""Execute the predeclared 25 pairs, preserving and saving every complete pair."""
from pathlib import Path
import json,subprocess,sys,time,hashlib,datetime,shutil,argparse,os
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic_json(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(p)
def statuses():
    records=[]
    for base in [1042,2042,3042,4042,5042]:
        for k in range(5):
            p=ROOT/'results'/f'seed{base}'/f'fold{k}/pair_status.json'
            r=json.loads(p.read_text()) if p.exists() else {}
            entry={'base_seed':base,'fold':k,'status':r.get('status','not_complete')}
            b=ROOT/'results'/f'seed{base}'/f'fold{k}/bundle.json'
            if b.exists():
                q=json.loads(b.read_text());z=ROOT/'checkpoints'/q['file']
                assert z.stat().st_size==q['bytes'] and sha(z)==q['sha256']
                entry['checkpoint']=q
            records.append(entry)
    atomic_json(ROOT/'Pass6_Progress.json',{'planned_pairs':25,'planned_fits':50,'completed_pairs':sum(r['status']=='pair_complete' for r in records),'updated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'pairs':records,'protocol_sha256':sha(ROOT/'protocol.json')})
    return records

def save_pair(base,k):
    key=f'seed{base}_fold{k}';receipt=ROOT/'provenance'/f'library_{key}.json'
    if receipt.exists():return # Never duplicate an uncertain/successful external write.
    p=ROOT/'checkpoints'/f'Pass6_Pair_S{base}_F{k}.zip'
    helper=ROOT/'library_helpers/library_upload.py'
    if not helper.exists():
        atomic_json(receipt,{'status':'not_saved','reason':'helper unavailable; verified local checkpoint retained'});return
    request={'uploads':[{'local_path':str(p),'purpose':'create_library_file','directory_id':'6ab58e8eb6048191a9e46d93ba8c66f9','library_artifact_type':'other'}]}
    with receipt.open('w') as f, (ROOT/'provenance'/f'library_{key}.stderr').open('w') as err:
        result=subprocess.run([sys.executable,str(helper)],input=json.dumps(request),text=True,stdout=f,stderr=err)
    print(json.dumps({'pair_checkpoint_save_returncode':result.returncode,'base_seed':base,'fold':k}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--no-persistent-save',action='store_true');a=p.parse_args()
    lock=json.loads((ROOT/'provenance/replication_lock.json').read_text());assert sha(ROOT/'protocol.json')==lock['protocol_sha256']
    assert json.loads((ROOT/'provenance/paired_smoke_qc.json').read_text())['status']=='passed'
    config=json.loads((ROOT/'protocol.json').read_text());start=time.monotonic();first=True
    for base in config['replicate_base_seeds']:
        for k in range(5):
            rows=statuses();r=next(t for t in rows if t['base_seed']==base and t['fold']==k)
            pair=ROOT/'results'/f'seed{base}'/f'fold{k}'
            if r['status']=='pair_complete':
                assert 'checkpoint' in r
                if not a.no_persistent_save:save_pair(base,k)
                continue
            if time.monotonic()-start>config['controller_budget_wall_seconds']:
                print('Prespecified available-runtime bound reached; incomplete manifest retained',flush=True);sys.exit(2)
            if pair.exists():
                target=ROOT/'provenance/interrupted_attempts'/f'seed{base}_fold{k}_{datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S")}'
                target.parent.mkdir(parents=True,exist_ok=True);shutil.move(pair,target)
            pair.mkdir(parents=True,exist_ok=False);pair.rmdir() # Parent exists; runner owns new pair directory.
            started=time.monotonic()
            log=ROOT/'provenance'/f'run_seed{base}_fold{k}.log'
            with log.open('w') as output:
                result=subprocess.run([sys.executable,str(ROOT/'src/pair_train.py'),'--base',str(base),'--fold',str(k)],stdout=output,stderr=subprocess.STDOUT)
            if result.returncode:
                statuses();print(json.dumps({'pair_failed':True,'base_seed':base,'fold':k,'returncode':result.returncode}),flush=True);sys.exit(result.returncode)
            records=statuses();completed=sum(t['status']=='pair_complete' for t in records);elapsed=time.monotonic()-started
            if first:
                estimate={'first_pair_wall_seconds':elapsed,'remaining_pairs':25-completed,'estimated_remaining_wall_minutes_at_this_rate':elapsed*(25-completed)/60,'basis':'first complete same-runtime pair including gradient tests/restoration/bundling; excludes later persistent-save time; no outer scores inspected'}
                atomic_json(ROOT/'provenance/runtime_estimate.json',estimate);first=False
            print(json.dumps({'completed_pairs':completed,'planned_pairs':25,'last_base_seed':base,'last_fold':k,'pair_wall_seconds':elapsed,'controller_elapsed_seconds':time.monotonic()-start}),flush=True)
            if not a.no_persistent_save:save_pair(base,k)
    atomic_json(ROOT/'provenance/replication_completion.json',{'status':'complete','completed_pairs':25,'completed_fits':50,'wall_seconds_this_controller_session':time.monotonic()-start,'test_metric_analysis_performed_by_controller':False})
