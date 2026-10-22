"""Advisor-facing interpretation and separate private reproducibility record."""
from pathlib import Path
import json
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];CLASSES=['Corrected','Normal','Reversal']
def j(n):return json.loads((ROOT/n).read_text())
def run():
    q=j('provenance/Pass6_independent_qc.json');assert q['status']=='passed'
    p=j('analysis/primary_attention_result.json');d=j('analysis/decision.json');hist=j('provenance/Pass5_complete_model_audit.json');old=hist['metrics'];t=pd.read_csv(ROOT/'Pass6_Attention_Replication_Results.csv');cost=j('analysis/measured_costs.json');fits=j('analysis/training_costs.json');comp=j('analysis/component_intervals.json')
    grand={a:t[(t.scope=='mean_of_five_seed_replicates')&(t.arm==a)].iloc[0] for a in ['H1','A1']};rep=t[t.scope=='replicate_paired_mean'];h1=grand['H1'];a1=grand['A1'];gain=(h1.macro_f1-old['C']['mean_fold_macro_f1'])*100
    sci='The repeated experiment supports an exploratory attention advantage under both reported conditional checks.' if d['attention_superiority_supported_on_both_conditional_checks'] else 'The repeated experiment does not establish a reliable predictive advantage from self-attention over the trained attention-disabled branch.'
    recommend='Present the spatially preserved frozen-CNN hybrid as the tested engineering contribution, together with the full attention ablation. Retain the conditional scope of the attention result.' if d['attention_superiority_supported_on_both_conditional_checks'] else 'Present the verified CNN-to-hybrid improvement as the engineering result. State that attention-specific superiority was not established. The trained nonattention branch is a competitive control; do not claim that the Transformer caused the CNN improvement or is essential.'
    attention_disadvantage=(p['mean_difference']<0 and p['approximate_seed_t_ci95'][1]<0 and p['component_conditional_ci95'][1]<0)
    if attention_disadvantage:
        sci='H1 scored below the trained A1 control in all five replicate means. Both separate conditional intervals favor A1. This locked replication shows an attention disadvantage on the primary endpoint within the fixed study; it does not establish that attention is generally harmful.'
        recommend='Use the trained A1 spatial CNN correction branch as the best-supported model family from this experiment, reporting its mean across all five seeds. Preserve H1 as the controlled negative comparison. The CNN improvement cannot be credited to self-attention. Do not select a best seed, claim a pruned deployment model, or begin another architecture search.'
    (ROOT/'analysis/scientific_recommendation.json').write_text(json.dumps({'attention_disadvantage_on_both_conditional_checks':attention_disadvantage,'interpretation':sci,'recommendation':recommend,'basis':'complete predeclared 50-fit results; reporting interpretation only, no training or metric changes'},indent=2)+'\n')
    def interval(v):return f'[{v[0]*100:+.4f}, {v[1]*100:+.4f}]'
    table='| Configuration | Pooled accuracy / mean pooled accuracy | Mean fold macro-F1 |\n|---|---:|---:|\n'
    for label,acc,f1 in [('Saved CNN',old['C']['pooled_accuracy'],old['C']['mean_fold_macro_f1']),('Original Pass5 H1',old['H1']['pooled_accuracy'],old['H1']['mean_fold_macro_f1']),('Original Pass5 A1',old['A1']['pooled_accuracy'],old['A1']['mean_fold_macro_f1']),('Pass6 H1, mean of five seeds',h1.accuracy,h1.macro_f1),('Pass6 A1, mean of five seeds',a1.accuracy,a1.macro_f1)]:table+=f'| {label} | {acc*100:.4f}% | {f1:.6f} |\n'
    latency={a:{bs:float(np.median([r['latency'][bs]['median_ms_per_image'] for r in cost['records'] if r['arm']==a])) for bs in ['1','64']} for a in ['C','H1','A1']}
    active={a:next(r['active_branch_params'] for r in cost['records'] if r['arm']==a) for a in ['H1','A1']}
    recall='| Visual class | CNN recall | H1 mean recall | A1 mean recall | H1 − CNN |\n|---|---:|---:|---:|---:|\n'
    for i,c in enumerate(CLASSES):recall+=f'| {c} | {old["C"]["recalls"][i]*100:.3f}% | {h1["recall_"+c]*100:.3f}% | {a1["recall_"+c]*100:.3f}% | {(h1["recall_"+c]-old["C"]["recalls"][i])*100:+.3f} pp |\n'
    brief=f'''# Final results and code for Dr. Taufique

22 October 2026. Private research handoff. The final experiment is complete: **50 new branch fits, 25 matched H1/A1 pairs, five predeclared seed replicates and all five fixed folds**.

We tested whether a small self-attention correction adds repeatable value to the otherwise matched frozen-CNN branch. The original CNN representation, classifier and spatial path were retained. H1 uses a compact Transformer with positional information, a spatial-preserving local readout and learned gated correction logits. A1 cancels the attention update during training while keeping the other branch layers.

{table}

The original Pass5 results now have direct checkpoint and per-example verification. All 302 original payload files were recovered byte-identically. The damaged ZIP container was replaced by verified small recovery parts; no historical predictions or weights were reconstructed to match an aggregate table.

The new H1-versus-A1 primary effect is **{p['mean_difference']*100:+.4f} macro-F1 percentage points**, averaging five fold differences within each replicate, then averaging the five replicates. It is positive in **{p['positive_replicates']}/5 replicates** and **{p['positive_fold_seed_pairs']}/25 fold–seed pairs**. The approximate 95% interval across the five seed-level means is **{interval(p['approximate_seed_t_ci95'])} pp**. The separate recorded-component interval, conditional on all 50 fitted models, is **{interval(p['component_conditional_ci95'])} pp**.

Across the five new replicates, H1 differs from the saved CNN by **{gain:+.4f} macro-F1 percentage points** and **{(h1.accuracy-old['C']['pooled_accuracy'])*100:+.4f} accuracy points**. The recorded-component interval for the new H1-versus-CNN macro-F1 effect is **{interval(comp['H1_minus_C']['macro_f1_ci95'])} pp**, conditional on the saved predictions and grouping. The trained A1 mean improves on the saved CNN by **{(a1.macro_f1-old['C']['mean_fold_macro_f1'])*100:+.4f} macro-F1 points** and **{(a1.accuracy-old['C']['pooled_accuracy'])*100:+.4f} accuracy points**; its component-conditional macro-F1 interval is **{interval(comp['A1_minus_C']['macro_f1_ci95'])} pp**. These comparisons do not establish unseen-writer generalization.

**Attention verdict:** {sci} Attention is trainable and used by H1; numerical use alone does not establish added predictive value. No best seed was selected.

{recall}

The original H1 worsened Normal recall by 1.654 points; the new H1 mean changes it by {(h1['recall_Normal']-old['C']['recalls'][1])*100:+.3f} points. The new A1 mean changes Normal recall by {(a1['recall_Normal']-old['C']['recalls'][1])*100:+.3f} points. Class regressions remain part of the result. Both branches retain 878,375 stored parameters, 14.58% above the 766,627-parameter CNN. Active trainable branch counts are H1 {active['H1']:,} and A1 {active['A1']:,}; inactive A1 tensors remain stored. Current warmed batch-1 inference is {latency['C']['1']:.4f}ms/image for CNN, {latency['H1']['1']:.4f} for H1 and {latency['A1']['1']:.4f} for A1. No pruned A1 deployment model was tested. Training costs and every class/fold/seed regression are included.

**Recommendation:** {recommend} This final pass closes model optimization; it does not launch another architecture search.

For reproduction, follow `FINAL_Source_Code/README.md`; `src/hybrid.py`, `protocol.json` and the source lock define the implementation. The results CSV preserves all comparisons. The figure package contains seven original and four new figure sets, each SVG/vector PDF/600-DPI PNG. The model index provides exact checkpoint/recovery hashes. The separate `FINAL_Independent_QC.md` is the private audit record.

The study has 6,563 operational visual labels and 5,568 recorded groups. These reused folds remain exploratory. The intervals condition on a fixed dataset and CNN; they do not cover unknown writers, full-CNN retraining, source shifts or clinical validity. The five training-seed streams are not five new datasets. The prior adverse source-guard finding remains unchanged. No manuscript was edited, no public repository was created and no advisor was contacted.
'''
    (ROOT/'README_FOR_DR_TAUFIQUE_FINAL.md').write_text(brief)
    # Full seed signs and costs belong in the private technical record.
    seedtable='| Replicate base seed | Mean paired fold macro-F1 difference (pp) | Pooled accuracy difference (pp) |\n|---|---:|---:|\n'
    for _,r in rep.iterrows():seedtable+=f'| {r.base_seed} | {r.macro_f1_difference*100:+.6f} | {r.accuracy_difference*100:+.6f} |\n'
    totals={a:{'fit_minutes':sum(r['fit_seconds'] for r in fits if r['arm']==a)/60,'CPU_process_minutes':sum(r['CPU_process_seconds'] for r in fits if r['arm']==a)/60} for a in ['H1','A1']}
    recover=j('recovered_pass5/Pass5_Recovery_Parts_Manifest.json')
    private=f'''# Final independent QC and reproducibility record

The post-interruption recovery restored all 25 authentic saved model bundles and the immutable source lock. Derived metrics, reports, figures, model-readback QC and current inference costs were regenerated after the temporary workspace reset; no models were refitted. Details and distinctions are in `POST_INTERRUPTION_RECOVERY.md`.\n\nStatus: **completed 50 full fits and 25 matched pairs**, with **{q['n_checks']} separate replication checks passed**. This is a separate implementation and readback in the same execution environment, not an external laboratory replication.

## Recovery and provenance

The historical ZIP was reported at 93,259,885 bytes with SHA-256 `5ef8c3190ccad382aa99249512bdc450d8b06722e8fe7f499a4e4284f495e186`; the surviving truncated prefix is 71,157,213 bytes, SHA-256 `5bc3e87aca99fbefa40f8d6e51daef3bc68d7cef94af8dd7c6ca826a69d674cc`, and lacks the central directory. No repeated user download was requested.

All 302 original payload entries survived in the preassembly stage, and every original size/hash matches. Original code, CNN/H1/A1 weights, OOF arrays and bootstrap draws are directly verified. The original full ZIP byte stream is unavailable; its reported container hash remains historical metadata. The **new** recovered ZIP is {recover['repacked_bytes']:,} bytes, SHA-256 `{recover['repacked_sha256']}`, delivered only as 12 <=8MiB parts plus a reconstruction manifest. Content recovery is complete; container repackaging is explicitly new. No historical model prediction or weight was regenerated.

Pass 2 and Pass 4 attachment hashes and CRCs match their authoritative values. The separate Pass5 figures ZIP has valid CRC and matches the recorded digest. The four fixed dataset hashes, row order, supports 2063/2600/1900, five test sizes 1313/1312/1312/1312/1314, and 5568 recorded groups match the accepted experiment. All original fit/validation/test memberships and group separation were reused. The 425-image component was retained. No 208k-image audit or nine-model benchmark was repeated.

The recovered original ten unit tests and 357 numerical checks passed again. A new read-only model audit restored 25 original CNN/H1/A1/sensitivity model-fold artifacts and verified all saved labels and scores. Original recorded training costs are authenticated logs, not newly remeasured training experiments.

## Source and training audit

The original hybrid architecture is retained. Only its seed argument and fixed augmentation/dropout seed offsets were parameterized; the exact diff is preserved. For the original default seeds, initial parameter hashes and restored outputs match original Pass5. The new training harness adds pair-level state/gradient checks, deterministic restart, compact branch-only serialization with the authenticated frozen CNN, checksums and bounded checkpoint delivery. Architecture, optimizer, learning rate, regularization, batch size, maximum 40 epochs and validation-only early stopping remain unchanged.

All CNN kernels, classifier weights and BatchNorm running state remain byte-identical during each optimizer probe and full fit. H1 attention gradients are finite and nonzero; A1 gradients and attention-weight changes are zero. Projection, FFN, positional parameters and classifier remain trainable. Every pair starts from identical common tensors. Matching augmentation streams preserve the nonzero pixel multiset; horizontal flips are absent. Augmentation is fitting-only. The loader materializes the fixed tensor; only fit rows enter optimization and inner-validation rows select the stopping epoch. No test score tunes a choice.

The paired two-epoch smoke fit used only 256 fit and 64 inner-validation rows at base 1042/fold 0; its weights were discarded. Five new unit tests passed. Training source and data/CNN hashes were locked before full fitting and before any new outer predictions. Every full pair uses one recorded runtime and the same maximum opportunities for its two arms. Incomplete pairs are preserved and rerun as whole pairs if necessary. Completed pairs are verified and skipped. All 50 completed checkpoints are restored separately, including exact class outputs, original memberships, full weight hashes and gate-off CNN recovery.

## Primary attention result and uncertainty

{sci}

{seedtable}

Primary mean difference: {p['mean_difference']*100:+.6f} pp. Seed standard deviation: {p['seed_sd']*100:.6f} pp. Approximate seed-t interval (df = 4): {interval(p['approximate_seed_t_ci95'])} pp. Empirical five-replicate bootstrap sensitivity: {interval(p['seed_bootstrap_sensitivity_ci95'])} pp. Component-conditional interval: {interval(p['component_conditional_ci95'])} pp.

The Student-t summary assumes approximate independent branch RNG streams conditional on the same data, folds and frozen CNN. There are only five predeclared streams. Folds overlap and are averaged within seed; 25 fold scores are never treated as 25 independent datasets. Component resampling uses 4000 whole-group draws within saved fold with the **same multiplicities across all five seed models**. The verifier independently reconstructs 16 draws per contrast using sklearn, reads back every quantile and reconstructs the full seed bootstrap. Equal-component weighting is an explicitly different sensitivity endpoint. The seed and component intervals have separate conditioning and are not combined into an unconditional population CI. Unknown-writer identity, grouping-rule error, source shifts, original-CNN seed variability and model-selection optimism remain outside scope.

Every completed probability array is finite, normalized and indexed to the exact original test rows. Every study image has one OOF prediction per arm/replicate; 32,815 repeated predictions per arm still represent 6563 unique images. Confusion matrices, all precision/recall/F1/support values, discordant labels, favorable/adverse folds, seed variability, source-class errors and giant-component sensitivity are retained. Primary metrics are independently checked with sklearn. Original CNN and Pass 5 fit results are separate, never a sixth replication.

## Costs and limits

Recorded new branch-fit totals: H1 {totals['H1']['fit_minutes']:.3f} wall minutes / {totals['H1']['CPU_process_minutes']:.3f} process-CPU minutes; A1 {totals['A1']['fit_minutes']:.3f} wall minutes / {totals['A1']['CPU_process_minutes']:.3f} process-CPU minutes. These exclude prior CNN fit, disposable smoke, gradient probes, final checkpoint export, inference, QC and delivery overhead. Periodic progress snapshots are included within the recorded fit intervals. Full-pipeline accounting adds the authentic inherited CNN fit once per five-fold pipeline; no CNN was retrained. Raw fit/CPU times are in all 50 statuses.

Same-hardware inference was measured after fitting with the fixed first predeclared seed 1042, all five folds, batches 1/64, ten warmups and 150 calls per case. All raw samples, medians and p95 values are supplied. A1 retains inactive tensors; a smaller active count is not a demonstrated pruned deployment model or speed improvement. Training and inference costs are disclosed even if the larger hybrid scores better.

The study is an exploratory visual-label experiment. It is not clinical diagnosis or verified unseen-writer generalization. Prior source-guard negatives remain unchanged. No best seed was chosen, labels/folds were not changed, no test-time ensemble was used, and no architecture search followed test results. There are no manuscript, MP1/MP2, public repository or external-contact changes.

## Deliverable integrity

All original accepted files remain untouched. Each new paired checkpoint contains both branch states, its authenticated frozen CNN, indices, probabilities, histories, source and a payload manifest. Each is <=8MiB. Larger recovered binaries are split at source into individually hashed <=8MiB parts; standard-library reconstruction checks every chunk, total size, joined SHA and ZIP CRC before use. Scientific figures use real verified results; existing Pass5 exports are copied byte-identically. New SVGs retain editable text, PDFs contain vector/text rather than embedded raster charts, and every lossless PNG decodes at 600 DPI. Plot source and dependency hashes accompany them.

Machine-readable evidence: `Pass5_complete_model_audit.json`, `Pass6_independent_qc.json`, `replication_lock.json`, `analysis_lock.json`, `Pass6_Progress.json`, all paired manifests and the final preservation/delivery manifests. Files are classified as recovered verified originals, newly executed results, derived packaging, or unavailable historical container bytes. No unavailable result is filled with an invented value. Delivery integrity/roundtrip checks are recorded separately once all final files are saved.
'''
    (ROOT/'FINAL_Independent_QC.md').write_text(private)
    definitions='''# Metric and row definitions

Scores and differences in CSV are fractions on 0–1 scales; multiply by 100 for percentage points. Macro-F1 equally averages Corrected, Normal, Reversal F1. Accuracy is correct/row count. Recalls use true-class denominators; precision uses predicted-class denominators. support columns count true-class rows.

`fold`: one arm, one actual base+fold seed, exact saved test rows. `replicate_unweighted_fold_mean`: arithmetic mean of five outer-fold metrics, not pooled F1. `replicate_pooled`: metric on 6,563 OOF predictions for one arm/replicate. `mean_of_five_seed_replicates`: primary macro-F1 averages the five replicate fold means; accuracy and class statistics average five replicate-pooled values. It does not pool repeated observations as independent images. `paired_fold`, `replicate_paired_mean`, and `mean_of_five_replicate_differences` store H1-A1 differences in separate `_difference` columns.

Phase `Pass5_verified` preserves original verified single-seed/sensitivity arms. It is not part of the five additional replicates. Scope `unweighted_fold_mean` and `pooled` retain the original definitions. N is 6,563 unique images for aggregate rows; Pass6 has 32,815 repeated predictions per arm but no increase in unique study size. Fold counts are 1,313, 1,312, 1,312, 1,312, 1,314. Class order and full denominators are preserved.

Confidence intervals are conditional as described in protocol.json and the final report. No independent-subject standard error is estimated from 25 fold values or repeated row counts. Source-class strata use the saved source key, not independently verified writers.
'''
    (ROOT/'METRIC_DEFINITIONS.md').write_text(definitions)
    print(json.dumps({'advisor_brief_words':len(brief.split()),'private_QC_written':True,'attention_verdict':d['verdict']}))
if __name__=='__main__':run()
