"""Wait for all pairs; run fixed analysis/QC/cost/export stages sequentially."""
from pathlib import Path
import json,time,subprocess,sys,datetime
ROOT=Path(__file__).resolve().parents[1]
def main():
    marker=ROOT/'provenance/replication_completion.json'
    while not marker.exists():time.sleep(20)
    state=json.loads(marker.read_text());assert state['status']=='complete' and state['completed_fits']==50
    stages=['analyze_replication.py','independent_replication_qc.py','measure_costs.py','figures_pass6.py','write_final_reports.py','figure_qa.py']
    records=[]
    for stage in stages:
        start=datetime.datetime.now(datetime.timezone.utc).isoformat()
        with (ROOT/'provenance'/('final_'+Path(stage).stem+'.log')).open('a') as log:
            result=subprocess.run([sys.executable,str(ROOT/'src'/stage)],stdout=log,stderr=subprocess.STDOUT)
        records.append({'stage':stage,'started_utc':start,'returncode':result.returncode})
        (ROOT/'provenance/postfit_pipeline_status.json').write_text(json.dumps({'stages':records,'status':'failed' if result.returncode else 'running'},indent=2)+'\n')
        if result.returncode:raise RuntimeError(stage+' failed; see its log')
    (ROOT/'provenance/postfit_pipeline_status.json').write_text(json.dumps({'stages':records,'status':'analysis_QC_exports_complete_pending_visual_review_and_packaging'},indent=2)+'\n')
if __name__=='__main__':main()
