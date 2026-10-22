"""Aggregate only completed predictions and compare paired recorded components."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def cm_metrics(cm, present=None):
    """Vectorized metrics; leading dimensions are preserved."""
    cm=np.asarray(cm,dtype=float)
    tp=np.diagonal(cm,axis1=-2,axis2=-1)
    support=cm.sum(axis=-1);predicted=cm.sum(axis=-2)
    recall=np.divide(tp,support,out=np.zeros_like(tp),where=support>0)
    f1=np.divide(2*tp,support+predicted,out=np.zeros_like(tp),where=support+predicted>0)
    classes=np.arange(3) if present is None else np.asarray(present)
    return {"accuracy":tp.sum(-1)/cm.sum(axis=(-2,-1)),"macro_f1":f1[...,classes].mean(-1),
            "balanced_recall":recall[...,classes].mean(-1),"recall":recall}


def confusion(y,p,weights=None):
    return np.bincount(y*3+p,weights=weights,minlength=9).reshape(3,3)


def conditional_bootstrap(y,pa,pb,groups,folds,replicates=4000,seed=20261020,present=None):
    """Paired resampling of whole components within each saved outer fold.

    Models, selected epochs, fold allocations and observed writer coverage are
    fixed. These intervals do not estimate retraining or population uncertainty.
    """
    if pd.DataFrame({"group":groups,"fold":folds}).groupby("group").fold.nunique().gt(1).any():
        raise ValueError("A bootstrap component crosses the supplied folds")
    rng=np.random.RandomState(seed);fold_values=[];pooled_a=[];pooled_b=[];equal_a=[];equal_b=[]
    for k in sorted(set(folds.tolist())):
        take=np.flatnonzero(folds==k);unique,inv=np.unique(groups[take],return_inverse=True)
        counts=np.bincount(inv);ng=len(unique)
        ca=np.zeros((ng,9));cb=np.zeros_like(ca)
        np.add.at(ca,(inv,y[take]*3+pa[take]),1)
        np.add.at(cb,(inv,y[take]*3+pb[take]),1)
        aa=[];bb=[];ea=[];eb=[]
        for start in range(0,replicates,100):
            r=min(100,replicates-start);w=rng.multinomial(ng,np.full(ng,1/ng),size=r)
            aa.append((w@ca).reshape(r,3,3));bb.append((w@cb).reshape(r,3,3))
            ea.append((w@(ca/counts[:,None])).reshape(r,3,3));eb.append((w@(cb/counts[:,None])).reshape(r,3,3))
        aa,bb,ea,eb=map(np.concatenate,[aa,bb,ea,eb])
        ma,mb=cm_metrics(aa,present),cm_metrics(bb,present)
        fold_values.append({key:mb[key]-ma[key] for key in ["accuracy","macro_f1","balanced_recall"]})
        pooled_a.append(aa);pooled_b.append(bb);equal_a.append(ea);equal_b.append(eb)
    answer={"replicates":replicates,"seed":seed,"n_components":int(len(np.unique(groups))),
            "resampling":"paired whole recorded components within saved fold; conditional on fitted predictions",
            "limitations":"Does not include retraining, group construction or unknown-writer uncertainty"}
    dist={}
    for metric in ["accuracy","macro_f1","balanced_recall"]:
        dist["mean_fold_"+metric]=np.mean([f[metric] for f in fold_values],axis=0)
    for name,aa,bb in [("pooled_image_weighted",pooled_a,pooled_b),("pooled_equal_component_weighted",equal_a,equal_b)]:
        ma,mb=cm_metrics(np.sum(aa,axis=0),present),cm_metrics(np.sum(bb,axis=0),present)
        for metric in ["accuracy","macro_f1","balanced_recall"]:dist[name+"_"+metric]=mb[metric]-ma[metric]
    for key,v in dist.items():answer[key+"_difference_ci95"]=np.quantile(v,[.025,.975]).tolist()
    return answer,dist


def aggregate(root):
    root=Path(root);data=root/"data";out=root/"results/comparison";out.mkdir(parents=True,exist_ok=True)
    s=pd.read_csv(data/"subset.csv");y=np.load(data/"y.npy");f=np.load(data/"fold.npy");g=s.group_id.to_numpy()
    table=[];complete={};status={}
    for model in ["baseline","translation"]:
        probabilities=np.full((len(y),3),np.nan,np.float32);filled=np.zeros(len(y),bool);done=[]
        for k in range(5):
            job=root/"results/training"/f"{model}_fold{k}";p=job/"status.json"
            if not p.exists():continue
            result=json.loads(p.read_text())
            if result["status"]!="complete":continue
            ids=np.load(job/"sample_indices.npz")["test"];probs=np.load(job/"probabilities.npy")
            if not np.array_equal(ids,np.flatnonzero(f==k)) or filled[ids].any():raise ValueError("OOF identity or duplicate assignment error")
            if probs.shape!=(len(ids),3) or not np.allclose(probs.sum(1),1,atol=1e-5):raise ValueError("Probability mismatch")
            probabilities[ids]=probs;filled[ids]=True;done.append(k)
            cm=confusion(y[ids],probs.argmax(1));m=cm_metrics(cm)
            table.append({"model":model,"fold":k,"n":len(ids),"accuracy":float(m["accuracy"]),
                          "macro_f1":float(m["macro_f1"]),"balanced_recall":float(m["balanced_recall"]),
                          "fit_seconds":result["fit_seconds"],"epochs_run":result["epochs_run"],
                          "restored_epoch":result["restored_monitored_best_epoch"],"seed":result["config"]["seed"]})
        status[model]={"completed_folds":done,"complete_oof":bool(filled.all())}
        if filled.all():
            np.save(out/f"{model}_oof_probabilities.npy",probabilities);np.save(out/f"{model}_oof_predictions.npy",probabilities.argmax(1))
            complete[model]=probabilities.argmax(1)
    if table:pd.DataFrame(table).to_csv(out/"fold_metrics.csv",index=False)
    if len(complete)==2:
        a,b=complete["baseline"],complete["translation"]
        rows=[]
        for model,p in complete.items():
            cm=confusion(y,p);m=cm_metrics(cm)
            w=np.array([1/np.sum(g==v) for v in g]);eq=cm_metrics(confusion(y,p,w))
            metric={"model":model,"n":len(y),"accuracy":float(m["accuracy"]),"macro_f1":float(m["macro_f1"]),
                    "balanced_recall":float(m["balanced_recall"]),"recall":m["recall"].tolist(),"confusion_matrix":cm.tolist(),
                    "equal_component_weighted_accuracy":float(eq["accuracy"]),"equal_component_weighted_macro_f1":float(eq["macro_f1"])}
            rows.append(metric)
        (out/"pooled_metrics.json").write_text(json.dumps(rows,indent=2)+"\n")
        ft=pd.DataFrame(table);aa=ft[ft.model.eq("baseline")].sort_values("fold").reset_index(drop=True);bb=ft[ft.model.eq("translation")].sort_values("fold").reset_index(drop=True)
        diffs=aa[["fold"]].copy()
        for metric in ["macro_f1","accuracy","balanced_recall"]:diffs[metric+"_difference"]=bb[metric]-aa[metric]
        diffs.to_csv(out/"paired_fold_differences.csv",index=False)
        intervals,distributions=conditional_bootstrap(y,a,b,g,f)
        np.savez_compressed(out/"paired_component_bootstrap.npz",**distributions)
        (out/"paired_component_uncertainty.json").write_text(json.dumps(intervals,indent=2)+"\n")
        mean_delta=float(diffs.macro_f1_difference.mean());recall_delta=np.array(rows[1]["recall"])-rows[0]["recall"]
        acceptance={"primary_mean_fold_macro_f1_difference":mean_delta,"mean_fold_macro_f1_positive":bool(mean_delta>0),
                    "pooled_recall_differences":recall_delta.tolist(),"no_recall_drop_over_0_02":bool(np.all(recall_delta>=-.02)),
                    "locked_point_criteria_met":bool(mean_delta>0 and np.all(recall_delta>=-.02)),
                    "conditional_primary_ci95":intervals["mean_fold_macro_f1_difference_ci95"],
                    "favorable_folds":int((diffs.macro_f1_difference>0).sum()),"clinical_or_confirmatory_claim":False}
        (out/"candidate_acceptance.json").write_text(json.dumps(acceptance,indent=2)+"\n")
        errors=s[["split","cls","file","group","group_id"]].copy();errors.insert(0,"row_id",range(len(y)))
        errors["fold"]=f;errors["true_label"]=y;errors["baseline_prediction"]=a;errors["translation_prediction"]=b
        errors["baseline_correct"]=a==y;errors["translation_correct"]=b==y
        errors.to_csv(out/"paired_row_level_predictions.csv",index=False)
        patterns=[]
        for (label,source),block in errors.groupby(["cls","group"],sort=True):
            aa=block.baseline_correct.to_numpy();bb=block.translation_correct.to_numpy()
            patterns.append({"visual_class":label,"source_key":source,"n":len(block),
                             "both_correct":int((aa&bb).sum()),"baseline_error_corrected":int((~aa&bb).sum()),
                             "new_candidate_error":int((aa&~bb).sum()),"both_wrong":int((~aa&~bb).sum())})
        pd.DataFrame(patterns).to_csv(out/"error_patterns_by_class_and_source.csv",index=False)
        for name,mask in [("giant_component",g==6276),("excluding_giant_component",g!=6276)]:
            vals=[]
            for model,p in complete.items():
                m=cm_metrics(confusion(y[mask],p[mask]));vals.append({"subset":name,"model":model,"n":int(mask.sum()),
                    **{metric:float(m[metric]) for metric in ["accuracy","macro_f1","balanced_recall"]}})
            pd.DataFrame(vals).to_csv(out/(name+"_sensitivity.csv"),index=False)
    source=[];source_preds={}
    for policy in ["source_historical","source_guarded"]:
        job=root/"results/training"/policy;p=job/"status.json"
        if not p.exists():continue
        r=json.loads(p.read_text())
        if r["status"]!="complete":continue
        idx=np.load(job/"sample_indices.npz");pr=np.load(job/"predictions.npy")
        source.append({"policy":policy,"n_fit":r["n_fit"],"n_validation":r["n_validation"],"n_test":r["n_test"],
                       "accuracy":r["accuracy"],"macro_f1_present":r["macro_f1_present"],"balanced_recall_present":r["balanced_recall_present"],
                       "fit_seconds":r["fit_seconds"],"epochs_run":r["epochs_run"],
                       "fit_Corrected":r["training_class_counts"][0],"fit_Normal":r["training_class_counts"][1],"fit_Reversal":r["training_class_counts"][2],
                       "remaining_test_linked_fit_rows":r["remaining_test_linked_fit_rows"],"predictions_of_absent_Corrected_class":int((pr==0).sum())})
        source_preds[policy]=(idx,pr)
    if source:pd.DataFrame(source).to_csv(out/"S2_source_policy_comparison.csv",index=False)
    if len(source_preds)==2:
        ia,pa=source_preds["source_historical"];ib,pb=source_preds["source_guarded"]
        if not np.array_equal(ia["test"],ib["test"]) or not np.array_equal(ia["validation"],ib["validation"]):raise ValueError("Source comparison memberships differ")
        te=ia["test"];ci,dist=conditional_bootstrap(y[te],pa,pb,g[te],np.zeros(len(te),int),present=[1,2])
        (out/"S2_source_conditional_uncertainty.json").write_text(json.dumps(ci,indent=2)+"\n")
        pd.DataFrame({"row_id":te,"true_label":y[te],"historical_policy_prediction":pa,"guarded_policy_prediction":pb}).to_csv(out/"S2_source_paired_predictions.csv",index=False)
    status["source_policies_completed"]=[r["policy"] for r in source]
    (out/"completion_status.json").write_text(json.dumps(status,indent=2)+"\n")
    return status


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,required=True)
    print(json.dumps(aggregate(p.parse_args().root),indent=2))
