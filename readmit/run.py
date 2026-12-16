"""Offline synthetic or user-supplied UCI retrospective research experiment."""
import argparse
import json
import platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve,precision_recall_curve
from . import __version__,data,models,scenario

ROOT=Path(__file__).resolve().parents[1]


def plot_results(out,res,scores,test,mode):
    selected=res["selected_by_validation_ap"]; y=test.target.to_numpy()
    fig,ax=plt.subplots(figsize=(7,5))
    for name in models.MODELS:
        p=scores[name]["test"]; fpr,tpr,_=roc_curve(y,p)
        ax.plot(fpr,tpr,label=f"{name} ({res['models'][name]['test']['auroc']:.3f})",linewidth=1.3)
    ax.plot([0,1],[0,1],"--",color="#94a3b8",label="Chance")
    ax.set(xlabel="False-positive rate",ylabel="True-positive rate",title=f"{mode}: patient-held-out ROC")
    ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/"roc.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,5))
    for name in models.MODELS:
        p=scores[name]["test"];precision,recall,_=precision_recall_curve(y,p)
        ax.plot(recall,precision,label=f"{name} ({res['models'][name]['test']['average_precision']:.3f})",linewidth=1.3)
    ax.axhline(y.mean(),linestyle="--",color="#94a3b8",label="Prevalence")
    ax.set(xlabel="Recall",ylabel="Precision",title=f"{mode}: patient-held-out PR")
    ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/"precision_recall.png",dpi=160);plt.close(fig)
    bins=res["selected_test_calibration_bins"]
    fig,ax=plt.subplots(figsize=(6,5))
    ax.plot([0,1],[0,1],"--",color="#94a3b8",label="Ideal")
    ax.plot([b["mean_probability"] for b in bins],[b["observed_rate"] for b in bins],"o-",color="#0e7490",label=selected)
    ax.set(xlim=(0,1),ylim=(0,1),xlabel="Mean calibrated score",ylabel="Observed fraction",title=f"{mode}: reliability (test)")
    ax.legend();fig.tight_layout();fig.savefig(out/"calibration.png",dpi=160);plt.close(fig)
    m=res["models"][selected]["test"]
    matrix=np.array([[m["tn"],m["fp"]],[m["fn"],m["tp"]]])
    fig,ax=plt.subplots(figsize=(5,5));ax.imshow(matrix,cmap="Blues")
    for i in range(2):
        for j in range(2):ax.text(j,i,str(matrix[i,j]),ha="center",va="center",color="white" if matrix[i,j]>matrix.max()/2 else "black")
    ax.set(xticks=[0,1],yticks=[0,1],xlabel="Predicted label",ylabel="Recorded label",title=f"{mode}: selected model at validation threshold")
    fig.tight_layout();fig.savefig(out/"confusion.png",dpi=160);plt.close(fig)
    importance=res["selected_validation_permutation"]
    shown=importance[:10][::-1]
    fig,ax=plt.subplots(figsize=(8,5))
    ax.barh([r["feature"] for r in shown],[r["validation_ap_drop"] for r in shown],color="#0e7490")
    ax.axvline(0,color="#64748b");ax.set(xlabel="AP decrease after permutation",title=f"{mode}: validation-only feature importance")
    fig.tight_layout();fig.savefig(out/"permutation_importance.png",dpi=160);plt.close(fig)


def run(output,config=None,uci_csv=None):
    cfg=config if config is not None else json.loads((ROOT/"config/demo.json").read_text())
    if not isinstance(cfg,dict) or set(cfg)!={"seed","synthetic_patients","rbf_training_cap","bootstrap_replicates"}:
        raise ValueError("invalid configuration")
    if type(cfg["seed"]) is not int or not 0<=cfg["seed"]<2**32:raise ValueError("invalid seed")
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise FileExistsError("output directory must be empty")
    if uci_csv is None:
        raw=data.simulate(cfg["seed"],cfg["synthetic_patients"]);provenance={"mode":"synthetic_only"}
        mode="Synthetic"
    else:
        raw,provenance=data.load_csv(uci_csv);mode="User-supplied UCI-schema"
    frame,audit=data.prepare(raw);parts=data.partition(frame,cfg["seed"])
    res,scores=models.evaluate(parts,cfg["seed"],cfg["rbf_training_cap"],cfg["bootstrap_replicates"])
    selected=res["selected_by_validation_ap"];m=res["models"][selected]["test"]
    hypothetical={name:scenario.illustration(m["flagged"],m["tp"],100,5000,rate)
                  for name,rate in [("low",.02),("middle",.10),("high",.20)]}
    report={"status":"retrospective_research_only_not_paper_replication_or_clinical_use",
            "manifest":{"version":__version__,"python":platform.python_version(),"numpy":np.__version__,
                         "pandas":pd.__version__,"scikit_learn":sklearn.__version__,"matplotlib":matplotlib.__version__,
                         "config":cfg,"provenance":provenance},
            "cohort":audit,"evaluation":res,"hypothetical_resource_scenario":hypothetical}
    # Export aggregations only. No patient IDs, encounter rows, scores per patient or trained weights.
    rows=[]
    for name,r in res["models"].items():
        for label in ("validation","test","test_at_fixed_0_5"):
            rows.append({"model":name,"partition_or_rule":label,**r[label]})
    pd.DataFrame(rows).to_csv(out/"aggregate_model_metrics.csv",index=False)
    pd.DataFrame(res["selected_validation_permutation"]).to_csv(out/"validation_feature_importance.csv",index=False)
    pd.DataFrame(res["selected_test_subgroup_audit"],columns=["attribute","group",*m.keys()]).to_csv(out/"aggregate_subgroup_audit.csv",index=False)
    pd.DataFrame(res["selected_test_calibration_bins"]).to_csv(out/"calibration_bins.csv",index=False)
    source=json.loads((ROOT/"data/paper_evidence.json").read_text())
    (out/"paper_reported_evidence_separate.json").write_text(json.dumps(source,indent=2)+"\n")
    plot_results(out,res,scores,parts["test"],mode)
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic",action="store_true")
    mode.add_argument("--uci-csv",type=Path,help="local authorized extracted diabetic_data.csv")
    p.add_argument("--config",type=Path)
    p.add_argument("--output",default="runs/demo")
    a=p.parse_args()
    r=run(a.output,json.loads(a.config.read_text()) if a.config else None,a.uci_csv)
    print(f"Complete: {r['cohort']['eligible_rows']} eligible encounters; {a.output}/report.json")


if __name__=="__main__":
    main()
