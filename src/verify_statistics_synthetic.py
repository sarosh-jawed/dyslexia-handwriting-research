"""Small non-study-data cross-check of shared component bootstrap arithmetic."""
from pathlib import Path
import json
import numpy as np
from sklearn.metrics import accuracy_score,f1_score,recall_score
from analyze_replication import conditional_draws
ROOT=Path(__file__).resolve().parents[1]
def metric(y,p,w):
    return {'accuracy':accuracy_score(y,p,sample_weight=w),'macro_f1':f1_score(y,p,sample_weight=w,labels=[0,1,2],average='macro',zero_division=0),'balanced_recall':recall_score(y,p,sample_weight=w,labels=[0,1,2],average='macro',zero_division=0),**{'recall_'+c:v for c,v in zip(['Corrected','Normal','Reversal'],recall_score(y,p,sample_weight=w,labels=[0,1,2],average=None,zero_division=0))}}
def main():
    rng=np.random.RandomState(915);n=150;fold=np.repeat(np.arange(5),30);y=np.tile(np.arange(3),50);groups=fold*100+np.tile(np.repeat(np.arange(10),3),5)
    pa=rng.randint(0,3,(5,n));pb=rng.randint(0,3,(5,n));R=23;seed=917
    actual=conditional_draws(y,pa,pb,groups,fold,R=R,seed=seed);rand=np.random.RandomState(seed);weights=np.zeros((R,n));equal=np.zeros((R,n))
    for k in range(5):
        ix=np.flatnonzero(fold==k);gg,inv=np.unique(groups[ix],return_inverse=True);counts=np.bincount(inv);w=rand.multinomial(len(gg),np.ones(len(gg))/len(gg),size=R)
        weights[:,ix]=w[:,inv];equal[:,ix]=w[:,inv]/counts[inv]
    expected={k:[] for k in actual}
    for b in range(R):
        vals={k:[] for k in metric(y,pa[0],np.ones(n))}
        for k in range(5):
            ix=np.flatnonzero(fold==k)
            for si in range(5):
                a=metric(y[ix],pa[si,ix],weights[b,ix]);c=metric(y[ix],pb[si,ix],weights[b,ix])
                for key in vals:vals[key].append(c[key]-a[key])
        for key in vals:expected[key].append(np.mean(vals[key]))
        for name,w in [('pooled_image_weighted',weights[b]),('pooled_equal_component_weighted',equal[b])]:
            sums={key:[] for key in vals}
            for si in range(5):
                a=metric(y,pa[si],w);c=metric(y,pb[si],w)
                for key in sums:sums[key].append(c[key]-a[key])
            for key,v in sums.items():expected[name+'_'+key].append(np.mean(v))
    errors={key:float(np.max(np.abs(actual[key]-expected[key]))) for key in actual}
    assert max(errors.values())<1e-13,errors
    report={'status':'passed','scope':'synthetic labels only; no study predictions read','draws':R,'checked_metrics_and_weightings':len(errors),'maximum_absolute_error':max(errors.values()),'errors':errors}
    (ROOT/'provenance/statistical_implementation_synthetic_qc.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
if __name__=='__main__':main()
