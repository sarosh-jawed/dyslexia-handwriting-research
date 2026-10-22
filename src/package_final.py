"""Build independently verifiable <=8 MiB deliveries from executed, audited files."""
from pathlib import Path
import json,hashlib,zipfile,io,csv,datetime,shutil
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'deliverables';LIMIT=8*1024*1024
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def j(p):return json.loads((ROOT/p).read_text())
def write(name,text):
    p=OUT/name;p.write_text(text);return p
def record(p,kind):
    assert p.stat().st_size<=LIMIT,p
    return {'file_name':p.name,'bytes':p.stat().st_size,'sha256':sha(p),'kind':kind,'workspace_path':str(p.resolve())}
def zip_verified(name,prefix,entries):
    # entries is a map of archive-relative paths to authentic local files.
    manifest={n:{'bytes':p.stat().st_size,'sha256':sha(p)} for n,p in sorted(entries.items())}
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for n,p in sorted(entries.items()):z.writestr(prefix+'/'+n,p.read_bytes())
        z.writestr(prefix+'/PAYLOAD_MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
    data=buf.getvalue();assert len(data)<=LIMIT,(name,len(data))
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        assert z.testzip() is None
        for n,v in manifest.items():
            b=z.read(prefix+'/'+n);assert len(b)==v['bytes'] and hashlib.sha256(b).hexdigest()==v['sha256']
    p=OUT/name;tmp=p.with_suffix('.zip.tmp');tmp.write_bytes(data);assert tmp.read_bytes()==data;tmp.replace(p)
    with zipfile.ZipFile(p) as z:assert z.testzip() is None
    return p
def files(base):return [p for p in sorted(base.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc']
def run():
    OUT.mkdir(exist_ok=True)
    assert j('provenance/replication_completion.json')['completed_fits']==50
    assert j('provenance/Pass6_independent_qc.json')['status']=='passed'
    fq=j('provenance/final_figure_qa.json');assert fq['mechanical_status']=='passed' and fq['visual_review']=='passed'
    old=j('reference/SOURCE_AND_FILE_MANIFEST.json');assert len(old)==302
    assert all(sha(ROOT/'reference'/v['path'])==v['sha256'] and (ROOT/'reference'/v['path']).stat().st_size==v['bytes'] for v in old)
    for n in ['README_FOR_DR_TAUFIQUE_FINAL.md','FINAL_Independent_QC.md','FINAL_Results_and_Ablations.csv','Pass6_Attention_Replication_Results.csv','METRIC_DEFINITIONS.md']:
        shutil.copy2(ROOT/n,OUT/n)
    change=write('SOURCE_CHANGE_REGISTER.md','''# Source and preservation register

All 302 original Pass5 payload files are authentic, byte-identical recovered originals. They remain immutable. The original complete ZIP container byte stream did not survive; its historical digest is not assigned to the newly created container.

The new hybrid implementation parameterizes the training seed only. The exact diff against the original is supplied as `provenance/hybrid_seed_parameterization.diff`. Default-seed initial weights and historical restored outputs were checked against Pass5. No architecture or hyperparameter search occurred.

New executable components implement matched branch fitting, gradient/freeze checks, compact checkpoints, paired recovery, the five locked additional seed replicates, statistical analysis, independent sklearn/model readbacks, costs, figures and packaging. The nine original training/core source files were hashed before full fits. The statistical implementation was separately hashed before aggregate new outer-test metrics. Reporting, export layout and packaging were added without changing any fit.

Compact checkpoints store the exact authenticated CNN once per pair and ordered trainable branch tensors for H1/A1. Tensor order, shape and full model hashes are checked at restore. This is a new lossless serialization of newly trained weights, not a reconstructed historical checkpoint. Optimizer slots are not delivered; interrupted fits restart from the original seed.

The seven original Pass5 figure sets are preserved byte-identically. Four new Pass6 figure sets derive only from independently verified complete results. Recovered originals, newly executed results and derived packaging are identified in `FINAL_Preservation_Change_Manifest.csv`. No unexecuted output is assigned an invented score or hash.
''')
    fmt=write('MODEL_CHECKPOINT_FORMAT.md','''# Paired checkpoint format and replay

Each `Pass6_Pair_S<base>_F<fold>.zip` is a standalone private model bundle under 8 MiB. Extract one and use the replay instructions here. It contains the original frozen CNN fold state, both compact branch states, the original fit/validation/test indices, probabilities and labels, per-fit histories/status, exact source, pinned requirements and `PAYLOAD_MANIFEST.json`.

With the pinned dependencies installed, run `python src/replay_pair.py --arm H1 --input64 normalized_input.npy --output H1_probabilities.npy` from the extracted bundle root; substitute A1 for the trained attention-disabled control. The input must be float32 `(N,64,64,1)` in 0–1. The original 28-pixel study tensor uses OpenCV INTER_LINEAR resize to 64 followed by division by 255. Raw external images require a justified matching preprocessing pipeline.

All 50 models were independently restored on their exact outer-test rows after training. A separately extracted standalone bundle replayed both branches byte-exactly on saved inner-validation images. Full dataset/controls and original Pass5 source/checkpoints are in the recovered Pass5 parts. No checkpoint requires a public model repository or paid resource.

These models predict operational handwriting-image labels, not clinical diagnoses. Use the complete mean-over-seeds result as the experimental headline; do not select a model because its outer-test score is best. No deployment model selection is prescribed by this package.
''')
    instruction=write('REASSEMBLE_INSTRUCTIONS.md','''# Download, verify and reconstruct

Every supplied file is at most 8 MiB. Download chosen files from `FINAL_Download_Index.md`; retain their exact filenames. There is no large archive to download again.

For the full authentic Pass5 inputs, download all 12 `Pass5_Recovered_Verified.zip.partNNN` files, `Pass5_Recovery_Parts_Manifest.json` and `reassemble_verified_parts.py` into one folder. Then run with Python 3.12 (standard library only):

```bash
python reassemble_verified_parts.py --manifest Pass5_Recovery_Parts_Manifest.json --output Pass5_Recovered_Verified.zip
```

The program checks each part's size and SHA-256, the reconstructed size/digest and ZIP CRC. It refuses to overwrite an existing output. Expected reconstructed size: 94,039,942 bytes. Expected new SHA-256: `56d2dffb9b2b4ce2977129888cba3efa3b7c1fc96c68dfb4e5eaf79771e35748`. This is a newly packaged container holding all 302 byte-identical original payloads; it is not the historical ZIP byte stream.

Extract the reconstructed archive, then follow `FINAL_Source_Code/README.md` to make a fresh reproduction workspace. The 25 `Pass6_Pair_*.zip` files are independently usable paired checkpoints; they do not need concatenation. Download only the pairs needed for model replay, or all 25 for the complete checkpoint record.

For a flat folder containing the final manifest and downloaded artifacts:

```bash
python verify_delivery.py --manifest FINAL_Delivery_Manifest.json --allow-missing
```

Omit `--allow-missing` to require every indexed artifact. Verification checks file sizes, SHA-256 and ZIP CRC. A missing file is reported, never silently considered verified. The manifest excludes itself and the download index to avoid self-referential hashes.
''')
    for n in ['reassemble_verified_parts.py','verify_delivery.py']:shutil.copy2(ROOT/'src'/n,OUT/n)
    shutil.copy2(ROOT/'recovered_pass5/Pass5_Recovery_Parts_Manifest.json',OUT/'Pass5_Recovery_Parts_Manifest.json')
    # Source package is runnable independently after authentic data/controls recovery.
    source={str(p.relative_to(ROOT)):p for folder in ['src','tests'] for p in files(ROOT/folder)}
    for name in ['README.md','protocol.json','requirements.txt','requirements-analysis.txt','provenance/replication_lock.json','provenance/analysis_lock.json','provenance/hybrid_seed_parameterization.diff','provenance/environment_freeze.txt','provenance/runtime_versions.json','recovered_pass5/Pass5_Recovery_Parts_Manifest.json']:
        source[name]=ROOT/name
    source['provenance/original_Pass5_payload_manifest.json']=ROOT/'reference/SOURCE_AND_FILE_MANIFEST.json'
    source[change.name]=change;source[fmt.name]=fmt
    source['POST_INTERRUPTION_RECOVERY.md']=ROOT/'POST_INTERRUPTION_RECOVERY.md'
    source['provenance/source_restoration_diffs.patch']=ROOT/'provenance/source_restoration_diffs.patch'
    sourcezip=zip_verified('FINAL_Source_Code.zip','FINAL_Source_Code',source)
    # Portable figure workspace: original exports/source and exact aggregate inputs.
    figs={}
    for p in files(ROOT/'reference/figures'):figs['Pass5/figures/'+p.name]=p
    for name in ['src/figures.py','src/common.py','src/accepted_statistics.py','Dyslexia_Pass5_Hybrid_Results.csv','protocol.json','results/analysis/pooled_metrics.json','results/analysis/comparisons.json','results/evaluation/costs.json']:
        figs['Pass5/'+name]=ROOT/'reference'/name
    for p in files(ROOT/'figures/Pass6'):figs['Pass6/figures/Pass6/'+p.name]=p
    for name in ['src/figures_pass6.py','src/figure_qa.py','Pass6_Attention_Replication_Results.csv','analysis/primary_attention_result.json','analysis/measured_costs.json','analysis/training_costs.json','provenance/Pass5_complete_model_audit.json','provenance/Pass6_independent_qc.json','protocol.json']:
        figs['Pass6/'+name]=ROOT/name
    f_read=write('FIGURE_REPRODUCTION.md','''# Figure source and inputs

The archive contains complete generation source and the exact aggregate inputs. All seven Pass5 SVG/PDF/PNG sets are byte-identical recovered originals. To regenerate their layout, use the supplied `Pass5/figures/export_figures_reliably.py` with the pinned environment; original export instructions and captions are preserved. Regenerated containers may have different metadata, so preserved original hashes remain authoritative.

From the extracted `Pass6` directory run `python src/figures_pass6.py` after installing the source package's pinned requirements and scipy. Exports go to `figures/Pass6`: four new figures, each editable SVG, vector PDF and lossless 600-DPI PNG. Captions identify conditioning, seed ranges, class regressions and cost definitions. Dependency manifests bind plots to real verified results. `src/figure_qa.py` additionally expects the immutable recovered reference at `Pass6/reference` for preservation checks; generation itself needs only the included aggregate inputs. Fonts are DejaVu Sans; SVG text remains editable and PDF fonts are embedded.
''')
    figs[f_read.name]=f_read
    figurezip=zip_verified('FINAL_Figures.zip','FINAL_Figures',figs)
    # Raw predictions plus analysis outputs allow recomputation without inference.
    results={str(p.relative_to(ROOT)):p for p in files(ROOT/'analysis')}
    for p in files(ROOT/'reference/results/evaluation'):
        if p.suffix in ['.npy','.json']:results['Pass5_verified/results/evaluation/'+p.name]=p
    for name in ['y.npy','fold.npy','subset.csv']:results['data/'+name]=ROOT/'data'/name
    for name in ['translation_oof_predictions.npy','translation_oof_probabilities.npy']:
        p=ROOT/'controls'/name
        if p.exists():results['controls/'+name]=p
    for n in ['FINAL_Results_and_Ablations.csv','Pass6_Attention_Replication_Results.csv','METRIC_DEFINITIONS.md']:results[n]=OUT/n
    resultszip=zip_verified('FINAL_Results_and_Predictions.zip','FINAL_Results_and_Predictions',results)
    bundles=[]
    for base in [1042,2042,3042,4042,5042]:
        for fold in range(5):
            p=ROOT/'checkpoints'/f'Pass6_Pair_S{base}_F{fold}.zip';r=record(p,'newly_executed_paired_models');r.update(base_seed=base,fold=fold)
            saved=j(f'results/seed{base}/fold{fold}/bundle.json');assert r['sha256']==saved['sha256'];bundles.append(r)
    recovery=j('recovered_pass5/Pass5_Recovery_Parts_Manifest.json')
    index=write('FINAL_Models_and_Predictions_Index.json',json.dumps({'status':'all50 fits independently restored','paired_bundles':bundles,'original_recovery':recovery,'serialization_notes':'MODEL_CHECKPOINT_FORMAT.md','predictions_package':record(resultszip,'derived_verified_predictions_and_metrics')},indent=2)+'\n')
    preservation=[{'classification':'unavailable_historical_container','path':'historical/original_full_Pass5.zip','bytes':'','sha256':'','verification':'Historical reported size 93259885 and SHA256 5ef8c3190ccad382aa99249512bdc450d8b06722e8fe7f499a4e4284f495e186 are metadata only; original complete ZIP byte stream unavailable. All302 payloads independently recovered.'}]
    for r in old:preservation.append({'classification':'recovered_verified_original','path':'Pass5/'+r['path'],'bytes':r['bytes'],'sha256':r['sha256'],'verification':'original size and SHA match; original models and predictions independently read back'})
    for folder in ['src','tests','analysis','results','figures/Pass6']:
        for p in files(ROOT/folder):
            if p.name=='progress_weights.npz':continue
            preservation.append({'classification':'newly_executed_result' if folder in ['analysis','results'] else 'new_implementation_or_figure','path':'Pass6/'+str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':sha(p),'verification':'frozen training lock and independent QC; figure QA where applicable'})
    manifestpath=OUT/'FINAL_Preservation_Change_Manifest.csv'
    with manifestpath.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['classification','path','bytes','sha256','verification']);w.writeheader();w.writerows(preservation)
    # Private evidence excludes authenticated transfer responses/URLs and helper internals.
    evidence={}
    excluded_prefixes=('library_','recovery_upload','materialization_','source_checkpoint_upload','final_upload')
    for p in files(ROOT/'provenance'):
        if p.name.startswith(excluded_prefixes):continue
        if p.suffix not in ['.json','.log','.txt','.diff']:continue
        evidence['provenance/'+str(p.relative_to(ROOT/'provenance'))]=p
    for p in files(ROOT/'results'):
        if p.suffix=='.json':evidence['results/'+str(p.relative_to(ROOT/'results'))]=p
    for n in ['FINAL_Independent_QC.md','FINAL_Preservation_Change_Manifest.csv','SOURCE_CHANGE_REGISTER.md','MODEL_CHECKPOINT_FORMAT.md']:evidence[n]=OUT/n
    evidence['POST_INTERRUPTION_RECOVERY.md']=ROOT/'POST_INTERRUPTION_RECOVERY.md'
    qczip=zip_verified('FINAL_Private_QC.zip','FINAL_Private_QC',evidence)
    embed_predictions=sum(p.stat().st_size for p in [sourcezip,figurezip,resultszip])<LIMIT-300000
    contents=write('ADVISOR_PACKAGE_CONTENTS.md','# Advisor package contents\n\nThe main handoff contains the research summary, results table, runnable source ZIP, scientific figures and model index. Extract nested ZIPs before using their instructions.\n\n'+('The raw predictions and analysis ZIP is embedded.\n\n' if embed_predictions else 'Send FINAL_Results_and_Predictions.zip alongside this handoff.\n\n')+'For full model verification, also send all 25 Pass6_Pair_*.zip bundles. Each contains both branches and its CNN fold. For full training reproduction, also send the 12 Pass5 recovery parts, manifest and reconstruction helper/instructions. Exact hashes are supplied. Each download is <=8 MiB.\n\nFINAL_Private_QC.zip and FINAL_Independent_QC.md are separate private researcher records. No files were sent automatically to the advisor.\n')
    advisor={p.name:p for p in [OUT/'README_FOR_DR_TAUFIQUE_FINAL.md',OUT/'FINAL_Results_and_Ablations.csv',OUT/'METRIC_DEFINITIONS.md',sourcezip,figurezip,index,fmt,contents]+([resultszip] if embed_predictions else [])}
    advisorzip=zip_verified('FINAL_Advisor_Handoff.zip','FINAL_Advisor_Handoff',advisor)
    artifacts=[]
    for p in sorted(OUT.iterdir()):
        if p.is_file() and p.name not in ['FINAL_Delivery_Manifest.json','FINAL_Download_Index.md','FINAL_Delivery_QC.json']:
            artifacts.append(record(p,'advisor_handoff' if p==advisorzip else 'derived_verified_delivery'))
    artifacts+=bundles
    for r in recovery['parts']:
        p=ROOT/'recovered_pass5'/r['name'];v=record(p,'recovered_originals_chunk');assert v['sha256']==r['sha256'];artifacts.append(v)
    names=[r['file_name'] for r in artifacts];assert len(set(names))==len(names)
    delivery={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'maximum_artifact_bytes':LIMIT,'completed_pairs':25,'completed_fits':50,'original_payloads_recovered_verified':302,'artifacts':artifacts,'self_exclusion':'This manifest, download index and later storage-readback receipt are excluded to avoid circular hashes.'}
    write('FINAL_Delivery_Manifest.json',json.dumps(delivery,indent=2)+'\n')
    text='# Final downloadable files\n\nAll artifacts below are individually at most 8 MiB. Start with the advisor handoff. The private QC package is separate. Keep exact filenames.\n\n'
    text+='## Advisor and reproducibility files\n\n'
    for r in artifacts:
        if r['kind'] not in ['newly_executed_paired_models','recovered_originals_chunk']:
            text+=f"- [{r['file_name']}](sandbox:{r['workspace_path']}) — {r['bytes']:,} bytes\n"
    text+=f"- [FINAL_Delivery_Manifest.json](sandbox:{OUT.resolve()}/FINAL_Delivery_Manifest.json) — exact SHA-256 checks\n\n## All 25 paired checkpoints\n\nEach bundle contains its own CNN fold and both H1/A1 branch states.\n\n| Base seed | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |\n|---|---|---|---|---|---|\n"
    for base in [1042,2042,3042,4042,5042]:
        row=[r for r in bundles if r['base_seed']==base];text+='| '+str(base)+' | '+' | '.join(f"[Pair {r['fold']+1}](sandbox:{r['workspace_path']})" for r in row)+' |\n'
    text+='\n## Authentic original data, source, models and figures: 12 recovery parts\n\nDownload all 12 parts and the reconstruction manifest/helper above for full recovery. These are parts of a newly packed, verified container, not the damaged historical download.\n\n'
    for r in artifacts:
        if r['kind']=='recovered_originals_chunk':text+=f"- [{r['file_name']}](sandbox:{r['workspace_path']}) — {r['bytes']:,} bytes\n"
    write('FINAL_Download_Index.md',text)
    print(json.dumps({'status':'packaged','artifacts':len(artifacts),'maximum_bytes':max(r['bytes'] for r in artifacts),'advisor_bytes':advisorzip.stat().st_size,'figures_bytes':figurezip.stat().st_size,'results_bytes':resultszip.stat().st_size},indent=2))
if __name__=='__main__':run()
