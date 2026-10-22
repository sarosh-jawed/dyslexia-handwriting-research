"""Verify every final download, archive payload and preserved execution lock."""
from pathlib import Path
import json,hashlib,zipfile,datetime
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    m=json.loads((ROOT/'deliverables/FINAL_Delivery_Manifest.json').read_text());checks=[]
    def ck(name,v):
        assert v,name;checks.append(name)
    lock=json.loads((ROOT/'provenance/replication_lock.json').read_text())
    ck('protocol lock unchanged',sha(ROOT/'protocol.json')==lock['protocol_sha256'])
    ck('training source lock unchanged',all(sha(ROOT/n)==h for n,h in lock['source_sha256'].items()))
    ck('original input lock unchanged',all(sha(ROOT/n)==h for n,h in lock['immutable_file_sha256'].items()))
    names=[];archives=0
    for r in m['artifacts']:
        p=Path(r['workspace_path']);ck(p.name+' filename',p.name==r['file_name']);names.append(p.name)
        ck(p.name+' size and limit',p.stat().st_size==r['bytes']<=8*1024*1024);ck(p.name+' sha',sha(p)==r['sha256'])
        if p.suffix=='.zip':
            with zipfile.ZipFile(p) as z:
                archives+=1;ck(p.name+' CRC',z.testzip() is None)
                manifests=[n for n in z.namelist() if n.count('/')==1 and n.endswith('/PAYLOAD_MANIFEST.json')]
                ck(p.name+' root manifest',len(manifests)==1);manifest=json.loads(z.read(manifests[0]));prefix=manifests[0].rsplit('/',1)[0]
                ck(p.name+' manifest coverage',set(z.namelist())=={prefix+'/'+n for n in manifest}|{manifests[0]})
                for n,v in manifest.items():
                    b=z.read(prefix+'/'+n);ck(p.name+' payload '+n,len(b)==v['bytes'] and hashlib.sha256(b).hexdigest()==v['sha256'])
    ck('unique names',len(names)==len(set(names)))
    ck('25 paired model downloads',sum(r['kind']=='newly_executed_paired_models' for r in m['artifacts'])==25)
    ck('12 original recovery parts',sum(r['kind']=='recovered_originals_chunk' for r in m['artifacts'])==12)
    ck('50-fit independent model audit passed',json.loads((ROOT/'provenance/Pass6_independent_qc.json').read_text())['completed_fits']==50)
    ck('visual review passed',json.loads((ROOT/'provenance/final_figure_qa.json').read_text())['visual_review']=='passed')
    record={'status':'passed','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'checks':len(checks),'artifacts':len(names),'ZIPs_with_payload_checks':archives,'maximum_bytes':max(r['bytes'] for r in m['artifacts']),'delivery_manifest_sha256':sha(ROOT/'deliverables/FINAL_Delivery_Manifest.json'),'check_names':checks}
    (ROOT/'provenance/final_local_delivery_qc.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps({k:v for k,v in record.items() if k!='check_names'}))
if __name__=='__main__':main()
