"""Create a fresh local reproduction from the recovered authentic reference."""
from pathlib import Path
import argparse,shutil,json,hashlib
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    ref=a.reference.resolve()
    if a.output.resolve().is_relative_to(ref):raise ValueError('Output must be outside the immutable reference directory')
    manifest=json.loads((ref/'SOURCE_AND_FILE_MANIFEST.json').read_text())
    assert len(manifest)==302 and all((ref/r['path']).stat().st_size==r['bytes'] and hashlib.sha256((ref/r['path']).read_bytes()).hexdigest()==r['sha256'] for r in manifest)
    if a.output.exists():raise FileExistsError('Choose a fresh output directory; originals are never overwritten')
    a.output.mkdir(parents=True)
    for name in ['src','tests']:shutil.copytree(ROOT/name,a.output/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copytree(ref,a.output/'reference',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for name in ['data','controls']:shutil.copytree(ref/name,a.output/name)
    for name in ['protocol.json','requirements.txt','requirements-analysis.txt','README.md']:
        if (ROOT/name).exists():shutil.copy2(ROOT/name,a.output/name)
    for name in ['provenance','results','checkpoints','figures','recovered_pass5']:(a.output/name).mkdir()
    shutil.copy2(ref/'provenance/pass2_config.json',a.output/'provenance/pass2_config.json')
    shutil.copy2(ROOT/'provenance/replication_lock.json',a.output/'provenance/original_replication_lock.json')
    shutil.copy2(ROOT/'recovered_pass5/Pass5_Recovery_Parts_Manifest.json',a.output/'recovered_pass5/Pass5_Recovery_Parts_Manifest.json')
    print('Verified original reference and created fresh workspace: '+str(a.output.resolve()))
