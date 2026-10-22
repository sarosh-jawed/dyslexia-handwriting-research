"""Four new figures, exclusively from verified Pass6 results; atomic vector/raster export."""
from pathlib import Path
import json,hashlib,io
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'figures/Pass6';BASES=[1042,2042,3042,4042,5042];CLASSES=['Corrected','Normal','Reversal']
COL={'C':'#42566B','H1':'#007E78','A1':'#B06A36'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':11,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white','axes.edgecolor':'#7b8791','axes.linewidth':.7})
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(fig,name):
    OUT.mkdir(parents=True,exist_ok=True)
    for ext in ['svg','pdf','png']:
        b=io.BytesIO();fig.savefig(b,format=ext,dpi=600,bbox_inches='tight',pad_inches=.12);data=b.getvalue()
        if ext=='png':
            with Image.open(io.BytesIO(data)) as im:im.load()
        p=OUT/f'{name}.{ext}';tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_bytes(data);assert tmp.read_bytes()==data;tmp.replace(p);assert p.read_bytes()==data
    plt.close(fig)
def grid(ax,axis='y'):ax.grid(axis=axis,alpha=.18);ax.set_axisbelow(True)
def run():
    assert json.loads((ROOT/'provenance/Pass6_independent_qc.json').read_text())['status']=='passed'
    t=pd.read_csv(ROOT/'Pass6_Attention_Replication_Results.csv');p=json.loads((ROOT/'analysis/primary_attention_result.json').read_text());cost=json.loads((ROOT/'analysis/measured_costs.json').read_text())
    pairs=t[t.scope=='paired_fold'];reps=t[t.scope=='replicate_paired_mean'];grand={a:t[(t.scope=='mean_of_five_seed_replicates')&(t.arm==a)].iloc[0] for a in ['H1','A1']}
    old=json.loads((ROOT/'provenance/Pass5_complete_model_audit.json').read_text())['metrics']
    fig,ax=plt.subplots(figsize=(9,4.1),layout='constrained');palette=['#506F86','#43889A','#007E78','#A08042','#7B629D']
    for j,k in enumerate(range(5)):
        v=[float(pairs[(pairs.base_seed.astype(str)==str(b))&(pairs.fold.astype(str)==str(k))].macro_f1_difference.iloc[0])*100 for b in BASES]
        ax.scatter(np.arange(5)+(j-2)*.055,v,color=palette[j],s=28,label=f'Fold {k+1}',zorder=3)
    means=np.array(p['replicate_mean_differences'])*100;ax.scatter(np.arange(5),means,marker='D',s=65,facecolors='white',edgecolors='#172C3B',linewidths=1.4,label='Five-fold mean',zorder=4)
    ax.axhline(0,color='#9A4540',linewidth=.9,linestyle='--');ax.set(xticks=np.arange(5),xticklabels=BASES,xlabel='Predeclared replicate base seed',ylabel='H1 − trained A1 macro-F1 (percentage points)',title='All 25 paired fold results • no seed selected');grid(ax)
    ax.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.19));save(fig,'P6_01_all_paired_seed_fold_differences')

    fig,axs=plt.subplots(1,2,figsize=(10,4.4),layout='constrained')
    names=['Saved CNN','Pass5 H1','Pass5 A1','Pass6 H1 mean','Pass6 A1 mean'];values=[old['C']['mean_fold_macro_f1'],old['H1']['mean_fold_macro_f1'],old['A1']['mean_fold_macro_f1'],grand['H1'].macro_f1,grand['A1'].macro_f1]
    colors=[COL['C'],COL['H1'],COL['A1'],COL['H1'],COL['A1']]
    for i,(v,c) in enumerate(zip(values,colors)):
        axs[0].scatter(v*100,i,color=c,s=43);axs[0].annotate(f'{v*100:.3f}',(v*100,i),xytext=(6,8 if i>=3 else 0),textcoords='offset points',va='bottom' if i>=3 else 'center',fontsize=8)
        if i>=3:
            arm='H1' if i==3 else 'A1';q=t[(t.scope=='replicate_unweighted_fold_mean')&(t.arm==arm)].macro_f1.to_numpy()*100;axs[0].plot([q.min(),q.max()],[i,i],color=c,linewidth=1.2,alpha=.6)
    axs[0].set(yticks=range(5),yticklabels=names,xlabel='Mean fold macro-F1 (%) • zoomed scale',title='CNN, historical fit and locked replication');axs[0].invert_yaxis();axs[0].margins(x=.24);grid(axs[0],'x')
    delta=p['mean_difference']*100
    for i,(key,label) in enumerate([('approximate_seed_t_ci95','Five seed means • t interval, df = 4'),('component_conditional_ci95','Recorded components • models fixed')]):
        lo,hi=np.array(p[key])*100;axs[1].plot([lo,hi],[i,i],color=COL['H1'],linewidth=2);axs[1].scatter(delta,i,color=COL['H1'],s=42);axs[1].text(.02,.88-i*.46,f'{delta:+.3f} [{lo:+.3f}, {hi:+.3f}] pp',transform=axs[1].transAxes,fontsize=9)
    axs[1].axvline(0,color='#9A4540',linestyle='--',linewidth=.9);axs[1].set(yticks=[0,1],yticklabels=['Seed variability','Component variability'],xlabel='H1 − trained A1 (percentage points)',title='Two separate conditional 95% intervals',ylim=(1.45,-.45));axs[1].margins(x=.2);grid(axs[1],'x')
    fig.text(.02,-.07,'Left: Pass6 point is the mean of five seed replicates; lines show observed seed ranges, not confidence intervals.\nRight: intervals have different conditioning; neither measures population, full-pipeline training or unknown-writer uncertainty.',fontsize=8)
    save(fig,'P6_02_attention_ablation_and_uncertainty')

    fig,axs=plt.subplots(1,2,figsize=(9,4.1),layout='constrained');xx=np.arange(3)
    for offset,arm in [(-.23,'C'),(0,'H1'),(.23,'A1')]:
        vals=np.array(old['C']['recalls'])*100 if arm=='C' else np.array([grand[arm]['recall_'+c] for c in CLASSES])*100
        axs[0].bar(xx+offset,vals,.23,color=COL[arm],label='Saved CNN' if arm=='C' else f'Pass6 {arm} mean')
        if arm!='C':
            errs=np.array([grand[arm]['recall_'+c+'_seed_sd'] for c in CLASSES])*100;axs[0].errorbar(xx+offset,vals,yerr=errs,fmt='none',ecolor='#172C3B',capsize=3,linewidth=1)
    axs[0].set(xticks=xx,xticklabels=CLASSES,ylabel='Pooled class recall (%)',ylim=(0,100),title='Recall • mean ± seed standard deviation');grid(axs[0])
    for j,c in enumerate(CLASSES):
        vals=reps['recall_'+c+'_difference'].to_numpy()*100;axs[1].scatter(np.full(5,j)+np.linspace(-.09,.09,5),vals,color=COL['H1'],s=24,alpha=.8,label='Seed replicate' if j==0 else None);axs[1].scatter(j,vals.mean(),marker='D',s=45,color='#172C3B',label='Five-seed mean' if j==0 else None);axs[1].annotate(f'{vals.mean():+.3f}',(j,vals.mean()),xytext=(-9 if j==2 else 9,11),textcoords='offset points',ha='right' if j==2 else 'left',fontsize=8,bbox={'facecolor':'white','edgecolor':'none','pad':.5,'alpha':.85})
    axs[1].axhline(0,color='#9A4540',linestyle='--',linewidth=.9);axs[1].set(xticks=xx,xticklabels=CLASSES,ylabel='H1 − trained A1 recall (percentage points)',title='Every seed-specific class trade-off');axs[1].margins(y=.25);grid(axs[1]);axs[1].legend(loc='lower left',frameon=False,fontsize=7)
    h,l=axs[0].get_legend_handles_labels();fig.legend(h,l,ncol=3,loc='lower center',bbox_to_anchor=(.5,-.06),frameon=False);save(fig,'P6_03_class_recall_tradeoffs')

    fig,axs=plt.subplots(2,2,figsize=(9,6.8),layout='constrained');xx=np.arange(3);arms=['C','H1','A1'];records=cost['records']
    vals=[next(r['stored_params'] for r in records if r['arm']==a)/1e6 for a in arms];axs[0,0].bar(xx,vals,color=[COL[a] for a in arms]);axs[0,0].set(xticks=xx,xticklabels=['CNN','H1','A1'],ylabel='Stored parameters (millions)',title='Stored footprint • A1 retains inactive tensors',ylim=(0,max(vals)*1.16))
    for i,v in enumerate(vals):axs[0,0].text(i,v+.014,f'{v:.3f}M',ha='center',fontsize=8)
    train=json.loads((ROOT/'analysis/training_costs.json').read_text());totals={a:[sum(r['fit_seconds'] for r in train if r['arm']==a and r['base_seed']==b)/60 for b in BASES] for a in ['H1','A1']}
    for i,a in enumerate(['H1','A1']):
        v=totals[a];axs[0,1].bar(i,np.mean(v),color=COL[a]);axs[0,1].vlines(i,min(v),max(v),color='#172C3B',linewidth=1.4)
    axs[0,1].set(xticks=[0,1],xticklabels=['H1','A1'],ylabel='Additional five-fold fit time (minutes)',title='Mean across five replicates • observed range')
    for ax,bs in zip(axs[1],['1','64']):
        for i,a in enumerate(arms):
            v=[r['latency'][bs]['median_ms_per_image'] for r in records if r['arm']==a];ax.bar(i,np.median(v),color=COL[a]);ax.vlines(i,min(v),max(v),color='#172C3B',linewidth=1.4)
        ax.set(xticks=xx,xticklabels=['CNN','H1','A1'],ylabel='Warmed CPU inference (ms / image)',title=f'Batch {bs} • median and range of five folds')
    for ax in axs.flat:grid(ax)
    fig.text(.02,-.04,'Latency uses the first predeclared replicate (1042), all folds, on one post-fit runtime. Model-only timing; 150 calls per fold/batch.\nTraining bars exclude the unchanged CNN’s inherited cost; full accounting and all 50 raw fit times accompany the results.',fontsize=8)
    save(fig,'P6_04_efficiency')
    captions={
      'P6_01_all_paired_seed_fold_differences':'Every within-fold H1-minus-trained-A1 macro-F1 difference across the five predefined seed replicates and five fixed folds. Colored points identify folds; white diamonds give the mean over five correlated folds within each replicate. No best seed was selected. Fold values are not treated as independent subject-level confirmations.',
      'P6_02_attention_ablation_and_uncertainty':'Left: saved CNN, original verified Pass5 H1/A1 and means of five new seed-replicate fold-mean macro-F1 scores; horizontal lines for Pass6 show observed seed ranges only. Right: the primary mean H1-A1 difference with an approximate Student-t interval over five seed-level fold means (df = 4, fixed data/CNN) and a separate 4000-draw recorded-component interval conditional on all 50 fitted models. The component draw is shared across all seed models. The two intervals must not be interpreted as one unconditional population interval. Reused folds, unknown writers and frozen-CNN seed uncertainty remain outside their scope.',
      'P6_03_class_recall_tradeoffs':'Pooled recalls for all three operational visual classes. Pass6 bars average the five replicate-specific pooled recalls; error bars are one standard deviation across branch-training seed replicates, not subject-level confidence limits. Right: all five paired H1-minus-trained-A1 recall differences and their means. Regressions are shown. These classes are not dyslexia diagnoses.',
      'P6_04_efficiency':'Stored parameter counts retain inactive attention weights in A1 for matched initialization and storage. Active branch counts are separately recorded. New five-fold branch-fitting time is summarized across five replicates with observed ranges. Inherited CNN training is not repeated and is excluded from these training bars. Latency uses matched current hardware and the first predeclared seed 1042 for all five folds: tf.function, preprocessed tensors, 10 warmups and 150 measured calls per fold and batch size. Bars show medians of fold medians and vertical lines their range. No claim of a pruned or faster A1 is inferred from inactive parameter count alone.'}
    (OUT/'FIGURE_CAPTIONS.md').write_text('\n\n'.join('## '+n+'\n'+v for n,v in captions.items())+'\n')
    deps=[ROOT/'Pass6_Attention_Replication_Results.csv',ROOT/'analysis/primary_attention_result.json',ROOT/'analysis/measured_costs.json',ROOT/'analysis/training_costs.json',ROOT/'provenance/Pass5_complete_model_audit.json',ROOT/'protocol.json',Path(__file__)]
    (OUT/'FIGURE_DEPENDENCIES.json').write_text(json.dumps({str(p.relative_to(ROOT)):sha(p) for p in deps},indent=2)+'\n')
if __name__=='__main__':run()
