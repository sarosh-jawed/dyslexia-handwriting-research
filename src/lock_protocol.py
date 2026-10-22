"""Lock a fresh reproduction only after audit/tests/fit-only smoke have passed."""
from pathlib import Path
import json,hashlib,datetime
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if __name__=='__main__':
    assert json.loads((ROOT/'provenance/Pass5_complete_model_audit.json').read_text())['status']=='passed'
    assert json.loads((ROOT/'provenance/paired_smoke_qc.json').read_text())['status']=='passed'
    old=json.loads((ROOT/'provenance/original_replication_lock.json').read_text());assert sha(ROOT/'protocol.json')==old['protocol_sha256']
    assert all(sha(ROOT/p)==h for p,h in old['source_sha256'].items()),'Recovered original training source changed'
    target=ROOT/'provenance/replication_lock.json'
    if target.exists():raise FileExistsError('Do not replace an existing execution lock')
    record={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'stage':'fresh reproduction before50 fits','protocol_sha256':sha(ROOT/'protocol.json'),'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'src').glob('*.py'))},'immutable_file_sha256':old['immutable_file_sha256'],'inherited_original_lock_sha256':sha(ROOT/'provenance/original_replication_lock.json')}
    assert all(sha(ROOT/p)==h for p,h in record['immutable_file_sha256'].items());target.write_text(json.dumps(record,indent=2)+'\n');print('Fresh reproduction locked.')
