"""Verify a flat folder of downloaded final artifacts without ML dependencies."""
from pathlib import Path
import argparse,json,hashlib,zipfile
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--allow-missing',action='store_true');a=p.parse_args();m=json.loads(a.manifest.read_text());passed=[];missing=[]
    for r in m['artifacts']:
        assert Path(r['file_name']).name==r['file_name'];f=a.manifest.parent/r['file_name']
        if not f.exists():missing.append(r['file_name']);continue
        assert f.stat().st_size==r['bytes']<=8*1024*1024,'Size mismatch: '+f.name
        h=hashlib.sha256()
        with f.open('rb') as g:
            for b in iter(lambda:g.read(1024*1024),b''):h.update(b)
        assert h.hexdigest()==r['sha256'],'SHA256 mismatch: '+f.name
        if f.suffix=='.zip':
            with zipfile.ZipFile(f) as z:assert z.testzip() is None,'ZIP CRC failure: '+f.name
        passed.append(f.name)
    print(json.dumps({'verified_files':len(passed),'missing':missing,'all_downloaded_files_valid':True,'all_present':not missing},indent=2))
    if missing and not a.allow_missing:raise SystemExit('Download the missing files or explicitly use --allow-missing to verify only your chosen subset.')
