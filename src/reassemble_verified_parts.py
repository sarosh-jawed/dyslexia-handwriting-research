"""Cross-platform standard-library join with per-part, total SHA and ZIP CRC checks."""
from pathlib import Path
import argparse,hashlib,json,zipfile,os

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path);p.add_argument('--verify-only',action='store_true');a=p.parse_args()
    m=json.loads(a.manifest.read_text());parts=m['parts'];assert [x['index'] for x in parts]==list(range(1,len(parts)+1))
    for v in parts:
        assert Path(v['name']).name==v['name'] and 0<v['bytes']<=8*1024*1024
        q=a.manifest.parent/v['name']
        if not q.is_file():raise FileNotFoundError('Missing part: '+str(q))
        assert q.stat().st_size==v['bytes'],'Wrong size: '+v['name'];assert sha(q)==v['sha256'],'Wrong SHA256: '+v['name']
    if a.verify_only:print('Every individual part matches its exact byte size and SHA256.');raise SystemExit(0)
    out=a.output or a.manifest.parent/m['repacked_name']
    if out.exists():raise FileExistsError('Preserve existing output; choose another --output: '+str(out))
    tmp=out.with_suffix(out.suffix+'.joining');h=hashlib.sha256();total=0
    with tmp.open('xb') as f:
        for v in parts:
            with (a.manifest.parent/v['name']).open('rb') as g:
                for b in iter(lambda:g.read(1024*1024),b''):f.write(b);h.update(b);total+=len(b)
        f.flush();os.fsync(f.fileno())
    assert total==m['repacked_bytes'] and h.hexdigest()==m['repacked_sha256'],'Joined file size/SHA mismatch'
    with zipfile.ZipFile(tmp) as z:assert z.testzip() is None,'ZIP CRC failed'
    tmp.replace(out);print(json.dumps({'output':str(out),'bytes':total,'sha256':h.hexdigest(),'ZIP_CRC':'passed'}))
