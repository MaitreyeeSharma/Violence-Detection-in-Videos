"""Binary classification evaluation with explicit grouping and split provenance."""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support,roc_auc_score,average_precision_score

def validate_predictions(data):
    required={"clip_id","group_id","split","label","score"}
    if missing:=required-set(data.columns):raise ValueError(f"Missing columns: {sorted(missing)}")
    d=data[list(sorted(required))].copy()
    if d.isna().any().any() or d.clip_id.duplicated().any():raise ValueError("Missing values or duplicate clip IDs")
    if not d.split.isin(["validation","test"]).all():raise ValueError("Only validation/test splits are allowed")
    if (d.groupby("group_id").split.nunique()>1).any():raise ValueError("Group leakage across splits")
    d["label"]=pd.to_numeric(d.label,errors="raise");d["score"]=pd.to_numeric(d.score,errors="raise")
    if not d.label.isin([0,1]).all() or not d.score.between(0,1).all():raise ValueError("Labels must be binary; scores must be probabilities in [0,1]")
    return d
def metrics(labels,scores,threshold):
    y=np.asarray(labels);s=np.asarray(scores);pred=(s>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    p,r,f,_=precision_recall_fscore_support(y,pred,average="binary",zero_division=0)
    both=len(np.unique(y))==2
    return {"threshold":float(threshold),"clips":len(y),"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp),
            "precision":float(p),"recall":float(r),"f1":float(f),"roc_auc":float(roc_auc_score(y,s)) if both else None,
            "average_precision":float(average_precision_score(y,s)) if both else None}
def evaluate(data):
    d=validate_predictions(data);v=d[d.split=="validation"];t=d[d.split=="test"]
    if len(v)==0 or len(t)==0 or v.label.nunique()!=2 or t.label.nunique()!=2:raise ValueError("Both splits need examples of both classes")
    sweep=[metrics(v.label,v.score,x) for x in np.linspace(.05,.95,19)]
    chosen=max(sweep,key=lambda x:(x["f1"],x["precision"],-abs(x["threshold"]-.5)))
    return {"selection":"maximize validation F1; tie break by precision and proximity to 0.5","validation":chosen,
            "test":metrics(t.label,t.score,chosen["threshold"]),"validation_sweep":sweep}
