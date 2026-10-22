"""Generate publication figures solely from verified saved numeric outputs.

SVG text remains editable. PDF contains vector paths/text, including heatmaps.
Every PNG is a lossless 600-DPI export of the same figure.
"""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,FancyBboxPatch,FancyArrowPatch
ROOT=Path(__file__).resolve().parents[1]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':11,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'svg.fonttype':'none','pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white','figure.facecolor':'white','axes.edgecolor':'#7b8791','axes.linewidth':.7})
COL={'C':'#42566B','H1':'#007E78','A1':'#B06A36','H1_matched':'#4D79AE','A1_matched':'#CF9362','H1_gate_off':'#7C8992','H1_attention_off':'#7B629D'}
LABEL={'C':'Saved CNN','H1':'Primary hybrid','A1':'Trained no-attention','H1_matched':'Hardware-paired hybrid','A1_matched':'Hardware-paired no-attention','H1_gate_off':'Hybrid gate off','H1_attention_off':'Hybrid attention off'}
def save(fig,name,out):
    for ext in ['svg','pdf','png']:fig.savefig(out/f'{name}.{ext}',dpi=600,bbox_inches='tight',pad_inches=.12)
    plt.close(fig)
def grid(ax):ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)

def architecture(out):
    fig,ax=plt.subplots(figsize=(10,5.6));ax.set(xlim=(0,10),ylim=(0,6));ax.axis('off')
    def box(x,y,w,h,text,color='#eef3f6'):
        p=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.07,rounding_size=.08',facecolor=color,edgecolor='#526773',linewidth=.8);ax.add_patch(p);ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=9)
    def arrow(a,b,text=None):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=10,color='#42566B',linewidth=1))
        if text:ax.text((a[0]+b[0])/2,(a[1]+b[1])/2+.1,text,ha='center',fontsize=8)
    box(.25,4.7,2,.65,'64 × 64 gray image\nCrop-free shifts in fit only')
    box(3.35,4.7,3,.65,'Frozen CNN blocks 1–3\n8 × 8 × 128 features')
    arrow((2.32,5.02),(3.27,5.02))
    box(.6,3.1,3,.8,'Frozen block 4 → 4 × 4 × 128\nFlatten → FC256 → CNN logits')
    arrow((4.1,4.62),(2.1,3.98))
    box(5.8,3.4,3.5,.7,'64 spatial tokens × 64 dimensions\nLinear projection + learned positions','#e4f3f0')
    arrow((5.8,4.62),(7.5,4.18))
    box(5.8,2.3,3.5,.7,'One Transformer block\n4-head attention + FFN128','#e4f3f0');arrow((7.55,3.32),(7.55,3.08))
    box(5.8,1.2,3.5,.7,'Local 2 × 2 pooling → flatten\nFC64 → 3 correction logits','#e4f3f0');arrow((7.55,2.22),(7.55,1.98))
    box(2.35,.15,3.2,.7,'CNN logits + sigmoid gate × correction\nSoftmax → three visual classes','#e4f3f0')
    arrow((3.68,3.5),(4.4,.92));arrow((7.5,1.12),(5.62,.5))
    ax.text(.25,5.75,'Spatial CNN path preserved; attention learns a gated correction',fontsize=13,fontweight='bold')
    ax.text(.3,2.25,'Frozen CNN: 766,627 parameters\nTrainable branch: 111,748 parameters\nTotal hybrid: 878,375 parameters',fontsize=9,linespacing=1.5)
    fig.text(.04,.015,'Gate off recovers the saved CNN. A1 disables self-attention during fitting; a separate H1 ablation disables it only at inference.',fontsize=8)
    save(fig,'01_architecture',out)

def run():
    r=ROOT/'results/analysis';out=ROOT/'figures';out.mkdir(exist_ok=True)
    t=pd.read_csv(ROOT/'Dyslexia_Pass5_Hybrid_Results.csv');p=json.loads((r/'pooled_metrics.json').read_text());comp=json.loads((r/'comparisons.json').read_text());cost=json.loads((ROOT/'results/evaluation/costs.json').read_text())
    architecture(out)
    fig,axs=plt.subplots(1,2,figsize=(9,3.7),layout='constrained')
    for ax,metric,title in zip(axs,['macro_f1','accuracy'],['Fold macro-F1','Fold accuracy']):
        for name in ['C','H1','A1']:
            v=t[(t.arm==name)&(t.scope=='fold')].sort_values('fold')[metric].to_numpy()*100
            ax.plot(np.arange(1,6),v,'o-',label=LABEL[name],color=COL[name],linewidth=1.4,markersize=4)
        ax.set(xlabel='Saved outer fold',ylabel=title+' (%)',xticks=range(1,6),ylim=(80,100),title=title+' • zoomed scale');grid(ax)
    axs[0].legend(loc='lower left',frameon=False)
    fig.suptitle('Identical held-out rows in five recorded-group folds',fontsize=12)
    save(fig,'02_paired_fold_performance',out)

    fig,axs=plt.subplots(1,2,figsize=(8,4.2),layout='constrained');classes=['Corrected','Normal','Reversal']
    for ax,name in zip(axs,['C','H1']):
        cm=np.array(p[name]['confusion_matrix']);perc=cm/cm.sum(1)[:,None]*100
        for i in range(3):
            for j in range(3):
                color=plt.get_cmap('Blues')(perc[i,j]/100)
                ax.add_patch(Rectangle((j-.5,i-.5),1,1,facecolor=color,edgecolor='white',linewidth=1))
                ax.text(j,i,f'{cm[i,j]:,}\n{perc[i,j]:.1f}%',ha='center',va='center',color='white' if perc[i,j]>55 else '#172C3B',fontsize=10)
        ax.set(xlim=(-.5,2.5),ylim=(2.5,-.5),xticks=range(3),yticks=range(3),xticklabels=classes,yticklabels=[f'{c}\n(n={n:,})' for c,n in zip(classes,cm.sum(1))],xlabel='Predicted visual class',ylabel='Recorded visual class',title=f'{LABEL[name]} • accuracy {p[name]["accuracy"]*100:.2f}%')
        ax.set_aspect('equal');ax.spines[['left','bottom']].set_visible(False)
    fig.suptitle('Same 6,563 out-of-fold cases • counts and row percentages',fontsize=12)
    save(fig,'03_confusion_matrices',out)

    fig,axs=plt.subplots(1,2,figsize=(9,3.7),layout='constrained');xx=np.arange(3)
    for off,name in [(-.2,'C'),(0,'H1'),(.2,'A1')]:
        v=[p[name]['recall_'+c]*100 for c in classes];axs[0].bar(xx+off,v,.2,label=LABEL[name],color=COL[name])
    axs[0].set(xticks=xx,xticklabels=classes,ylim=(0,100),ylabel='Pooled recall (%)',title='Class-wise recall');axs[0].legend(frameon=False,loc='lower left');grid(axs[0])
    d=comp['H1_minus_C']['pooled_recall_difference'];axs[1].bar(xx,np.array(d)*100,color=[COL['H1'] if v>=0 else '#B24B45' for v in d],width=.5);axs[1].axhline(0,color='#526773',linewidth=.8)
    for i,v in enumerate(d):axs[1].annotate(f'{v*100:+.3f}',(i,v*100),xytext=(0,5 if v>=0 else -13),textcoords='offset points',ha='center',fontsize=9)
    lim=max(abs(np.array(d)*100).max()*1.45,.5);axs[1].set(xticks=xx,xticklabels=classes,ylim=(-lim,lim),ylabel='Hybrid minus CNN (percentage points)',title='Recall changes, including regressions');grid(axs[1])
    save(fig,'04_class_recall',out)

    names=['C','H1_gate_off','A1','H1_attention_off','H1','H1_matched','A1_matched'];fig,ax=plt.subplots(figsize=(9,4.2),layout='constrained')
    v=[float(t[(t.arm==n)&(t.scope=='unweighted_fold_mean')].macro_f1.iloc[0])*100 for n in names]
    for i,n in enumerate(names):ax.scatter(v[i],i,color=COL[n],s=48,zorder=3);ax.text(v[i]+.025,i,f'{v[i]:.3f}',va='center',fontsize=9)
    ax.set(yticks=range(len(names)),yticklabels=[LABEL[n] for n in names],xlabel='Unweighted mean fold macro-F1 (%) • zoomed scale',title='Attention ablations and hardware recovery sensitivity');ax.invert_yaxis();ax.set_xlim(min(v)-.2,max(v)+.3);ax.grid(axis='x',alpha=.18)
    save(fig,'05_attention_ablation',out)

    fig,ax=plt.subplots(figsize=(9,3.6),layout='constrained')
    items=[('H1_minus_C','Primary hybrid − saved CNN'),('H1_matched_minus_A1_matched','Hardware-paired hybrid − no-attention'),('H1_minus_attention_off','Primary hybrid − its attention-off output'),('H1_matched_minus_H1','Hardware-paired hybrid − primary hybrid')]
    for i,(key,label) in enumerate(items):
        c=comp[key];delta=c['mean_fold_macro_f1_difference']*100;lo,hi=np.array(c['conditional_uncertainty']['mean_fold_macro_f1_difference_ci95'])*100
        ax.plot([lo,hi],[i,i],color=COL['H1'],linewidth=2);ax.scatter(delta,i,color=COL['H1'],s=36);ax.text(hi+.025,i,f'{delta:+.3f} [{lo:+.3f}, {hi:+.3f}]',va='center',fontsize=8)
    ax.axvline(0,color='#B24B45',linestyle='--',linewidth=.9);ax.set(yticks=range(len(items)),yticklabels=[v[1] for v in items],xlabel='Difference in mean fold macro-F1 (percentage points)',title='Paired component-conditional 95% intervals');ax.invert_yaxis();ax.margins(x=.45);ax.grid(axis='x',alpha=.16)
    fig.text(.03,-.045,'4,000 paired whole-component resamples within each fold. Models and folds fixed; no training-seed or population uncertainty.',fontsize=8)
    save(fig,'06_conditional_uncertainty',out)

    fig,axs=plt.subplots(2,2,figsize=(9,6.7),layout='constrained');names=['C','H1','A1'];xx=np.arange(3)
    params=[next(c for c in cost if c['arm']==n)['params']/1e6 for n in names];axs[0,0].bar(xx,params,color=[COL[n] for n in names]);axs[0,0].set(ylabel='Stored parameters (millions)',title='Model footprint',xticks=xx,xticklabels=[LABEL[n] for n in names])
    for i,v in enumerate(params):axs[0,0].text(i,v+.01,f'{v:.3f}M',ha='center',fontsize=8)
    axs[0,0].set_ylim(0,max(params)*1.15)
    base=[sum(c['original_CNN_fit_seconds'] for c in cost if c['arm']==n)/60 for n in names];extra=[sum(c['incremental_fit_seconds'] for c in cost if c['arm']==n)/60 for n in names]
    axs[0,1].bar(xx,base,color=COL['C'],label='Inherited CNN fit time');axs[0,1].bar(xx,extra,bottom=base,color=[COL[n] for n in names],alpha=.65,label='Additional branch fit time');axs[0,1].set(ylabel='Five-fold training time (minutes)',title='Full pipeline training cost',xticks=xx,xticklabels=[LABEL[n] for n in names]);axs[0,1].legend(frameon=False,fontsize=7)
    for ax,bs in zip(axs[1],['1','64']):
        for i,n in enumerate(names):
            vals=[c['latency'][bs]['median_ms_per_image'] for c in cost if c['arm']==n];ax.bar(i,np.median(vals),color=COL[n]);ax.vlines(i,min(vals),max(vals),color='#152D3A',linewidth=1.4)
        ax.set(ylabel='Warmed inference (ms / image)',title=f'CPU batch {bs} • median and fold range',xticks=xx,xticklabels=[LABEL[n] for n in names])
    for ax in axs.flat:grid(ax);ax.tick_params(axis='x',labelsize=7)
    save(fig,'07_costs',out)

    captions={
      '01_architecture':'Frozen CNN retains its fourth block, spatial flattening and original classifier. The attention branch receives third-block spatial tokens and adds gated residual logits. The gate-off output recovers the saved CNN. A1 has an identically initialized branch with self-attention updates zeroed throughout training.',
      '02_paired_fold_performance':'All three fitted configurations use the same 6,563 held-out rows and five grouped folds. One fixed seed per fold; zoomed 80–100% axes. Fold variation combines split and seed effects.',
      '03_confusion_matrices':'Pooled out-of-fold confusion matrices on identical 6,563 images. Each cell displays count and percentage of its true-label row. Fill encodes 0–100% using a common scale. Visual labels are not diagnoses.',
      '04_class_recall':'Pooled recall and hybrid-minus-CNN changes for all three visual classes. No class is omitted. The change panel has a separate percentage-point scale.',
      '05_attention_ablation':'Mean of five fold macro-F1 values, distinguishing saved CNN, zero gate, trained attention-disabled branch, inference-only attention disabling and hardware-paired hybrid sensitivity. Original H1 remains primary. Hardware pairing uses the original AMD pair at fold 0, completed Intel H1 reruns with Intel A1 at folds 1–2, and original AMD H1 with AMD A1 reruns at folds 3–4 after a second reset. Both paired arms are shown. The recovery amendment preceded test inference. Inference disabling measures perturbation sensitivity; trained A1 controls adaptation.',
      '06_conditional_uncertainty':'4,000 paired whole-component resamples within saved folds; percentile 95% intervals conditional on fitted models, selected epochs, observed data and recorded groups. The attention-specific contrast pairs CPU hardware within fold. The final contrast measures runtime numerical sensitivity, not independent training seeds. Intervals do not cover retraining or independent-writer uncertainty; multiple comparisons are exploratory without multiplicity adjustment.',
      '07_costs':'Stored parameter count, inherited-plus-new five-fold fit time, and same-hardware CPU inference. Latency is measured with preprocessed tensors and tf.function, ten warm-ups and 150 timed calls per fold per batch size. Bars show median across fold medians and lines their range. A1 retains inactive attention tensors for matched storage; full costs and active counts are in costs.json. Inherited training time was measured in the earlier runtime; it is a recorded cost, not a new same-hardware training benchmark.'}
    (out/'FIGURE_CAPTIONS.md').write_text('\n\n'.join('## '+k+'\n'+v for k,v in captions.items())+'\n')
    deps=[ROOT/'Dyslexia_Pass5_Hybrid_Results.csv',r/'pooled_metrics.json',r/'comparisons.json',ROOT/'results/evaluation/costs.json',ROOT/'protocol.json',Path(__file__)]
    (out/'FIGURE_DEPENDENCIES.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in deps},indent=2)+'\n')
if __name__=='__main__':run()
