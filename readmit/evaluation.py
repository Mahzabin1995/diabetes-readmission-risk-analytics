"""Discrimination, threshold metrics, held-out calibration and patient-cluster uncertainty."""
import numpy as np
from sklearn.metrics import (roc_auc_score,average_precision_score,brier_score_loss,confusion_matrix,
                             precision_score,recall_score,f1_score,balanced_accuracy_score,precision_recall_curve)


def validate(y,p):
    y=np.asarray(y);p=np.asarray(p,dtype=float)
    if y.ndim!=1 or y.shape!=p.shape or not len(y) or not np.isin(y,[0,1]).all() or not np.isfinite(p).all() or ((p<0)|(p>1)).any():
        raise ValueError("invalid labels or probability vector")
    return y,p


def choose_threshold(y,p):
    """Highest F1 on validation; highest threshold if tied. Not a clinical rule."""
    y,p=validate(y,p)
    if len(np.unique(y))!=2:raise ValueError("threshold selection needs both classes")
    precision,recall,thresholds=precision_recall_curve(y,p)
    denom=precision[:-1]+recall[:-1]
    f=np.divide(2*precision[:-1]*recall[:-1],denom,out=np.zeros_like(denom),where=denom>0)
    winners=np.flatnonzero(np.isclose(f,f.max(),rtol=1e-12,atol=1e-12))
    return float(thresholds[winners[-1]])


def calibration_bins(y,p,bins=10):
    y,p=validate(y,p)
    if type(bins) is not int or bins<2:raise ValueError("at least two bins")
    edges=np.linspace(0,1,bins+1); idx=np.minimum(np.searchsorted(edges,p,side="right")-1,bins-1)
    result=[]
    for i in range(bins):
        take=idx==i
        if take.any():result.append({"bin":i,"n":int(take.sum()),"mean_probability":float(p[take].mean()),"observed_rate":float(y[take].mean())})
    return result


def metrics(y,p,threshold=.5):
    y,p=validate(y,p)
    if not 0<=threshold<=1:raise ValueError("invalid threshold")
    pred=(p>=threshold).astype(int)
    tn,fp,fn,tp=map(int,confusion_matrix(y,pred,labels=[0,1]).ravel())
    both=len(np.unique(y))==2
    bins=calibration_bins(y,p)
    return {"n":int(len(y)),"positives":int(y.sum()),"prevalence":float(y.mean()),"threshold":threshold,
            "auroc":float(roc_auc_score(y,p)) if both else None,
            "average_precision":float(average_precision_score(y,p)) if both else None,
            "brier":float(brier_score_loss(y,p)),
            "ece":float(sum(r["n"]*abs(r["mean_probability"]-r["observed_rate"]) for r in bins)/len(y)),
            "accuracy":float((pred==y).mean()),
            "balanced_accuracy":float(balanced_accuracy_score(y,pred)) if both else None,
            "precision":float(precision_score(y,pred,zero_division=0)),
            "recall":float(recall_score(y,pred,zero_division=0)),
            "specificity":tn/(tn+fp) if tn+fp else None,
            "f1":float(f1_score(y,pred,zero_division=0)),
            "flagged":int(pred.sum()),"tn":tn,"fp":fp,"fn":fn,"tp":tp}


def clustered_bootstrap(y,p,groups,seed=42,reps=200):
    """Patient-cluster resampling of fixed held-out predictions; percentile interval."""
    y,p=validate(y,p);groups=np.asarray(groups)
    if groups.shape!=y.shape or type(reps) is not int or not 10<=reps<=2000:raise ValueError("invalid bootstrap input")
    grouped={}
    for i,g in enumerate(groups):grouped.setdefault(g,[]).append(i)
    blocks=[np.asarray(grouped[g],dtype=int) for g in sorted(grouped)]
    unique=list(grouped)
    rng=np.random.default_rng(seed); auc=[];ap=[]
    for _ in range(reps):
        ix=np.concatenate([blocks[i] for i in rng.integers(0,len(blocks),size=len(blocks))])
        if len(np.unique(y[ix]))==2:
            auc.append(roc_auc_score(y[ix],p[ix]));ap.append(average_precision_score(y[ix],p[ix]))
    def interval(v):
        return [float(x) for x in np.percentile(v,[2.5,97.5])] if len(v)>=10 else None
    return {"requested_replicates":reps,"valid_replicates":len(auc),
            "auroc_95_percentile_interval":interval(auc),"ap_95_percentile_interval":interval(ap),
            "scope":"fixed_model_patient_cluster_bootstrap_not_external_validation"}


def subgroup_audit(frame,p,threshold,min_n=50,min_class=10):
    y,p=validate(frame.target,p)
    rows=[]
    for column in ("age","gender","race"):
        for name in sorted(frame[column].unique()):
            mask=(frame[column].to_numpy()==name)
            n=int(mask.sum()); positives=int(y[mask].sum())
            if n<min_n or positives<min_class or n-positives<min_class:
                continue
            m=metrics(y[mask],p[mask],threshold)
            rows.append({"attribute":column,"group":str(name),**m})
    return rows
