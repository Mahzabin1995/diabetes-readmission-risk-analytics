"""Paper-inspired SVM and independent class-aware comparison models."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC,LinearSVC
from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from .data import NUM,CATS
from .evaluation import metrics,choose_threshold,clustered_bootstrap,subgroup_audit,calibration_bins

MODELS=("numeric_svm","balanced_rbf_svm","linear_svm","logistic","forest","gradient_boosting")


def columns(name):
    return NUM if name=="numeric_svm" else NUM+CATS


def make_model(name,seed=42):
    trans=[("num",make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),StandardScaler()),NUM)]
    if name!="numeric_svm":
        trans.append(("cat",OneHotEncoder(handle_unknown="ignore",sparse_output=False),CATS))
    prep=ColumnTransformer(trans)
    estimators={"numeric_svm":SVC(C=1,kernel="rbf",gamma="scale",probability=False),
                "balanced_rbf_svm":SVC(C=1,kernel="rbf",gamma="scale",class_weight="balanced",probability=False),
                "linear_svm":LinearSVC(C=1,class_weight="balanced",dual="auto",max_iter=5000,random_state=seed),
                "logistic":LogisticRegression(C=1,class_weight="balanced",max_iter=1000,random_state=seed),
                "forest":RandomForestClassifier(n_estimators=120,min_samples_leaf=8,class_weight="balanced_subsample",random_state=seed,n_jobs=1),
                "gradient_boosting":HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=20,
                                      class_weight="balanced",early_stopping=False,random_state=seed)}
    if name not in estimators:raise ValueError("unknown candidate")
    return make_pipeline(prep,estimators[name])


def raw_score(model,x):
    if hasattr(model,"decision_function"):
        return np.asarray(model.decision_function(x),dtype=float)
    p=np.clip(model.predict_proba(x)[:,1],1e-6,1-1e-6)
    return np.log(p/(1-p))


class Calibrated:
    """The separate calibration partition alone fits the monotonic sigmoid."""
    def __init__(self,model,feature_columns):
        self.model=model;self.feature_columns=list(feature_columns);self.calibrator=None
    def fit_calibration(self,cal):
        s=raw_score(self.model,cal[self.feature_columns])
        if cal.target.nunique()!=2:raise ValueError("calibration needs both labels")
        self.calibrator=LogisticRegression(C=1,max_iter=500).fit(s.reshape(-1,1),cal.target)
        return self
    def predict(self,frame):
        if self.calibrator is None:raise RuntimeError("calibrator not fitted")
        s=raw_score(self.model,frame[self.feature_columns])
        return self.calibrator.predict_proba(s.reshape(-1,1))[:,1]


def cap_training(train,max_rows,seed):
    if type(max_rows) is not int or max_rows<100:raise ValueError("invalid SVM cap")
    if len(train)<=max_rows:return train
    # Stratified encounter subsample from training patients only; no held-out access.
    from sklearn.model_selection import train_test_split
    chosen,_=train_test_split(train,train_size=max_rows,stratify=train.target,random_state=seed)
    return chosen


def evaluate(parts,seed=42,rbf_cap=8000,bootstrap_reps=200):
    result={"splits":{k:{"rows":len(v),"patients":int(v.patient_nbr.nunique()),"positives":int(v.target.sum()),
                          "prevalence":float(v.target.mean())} for k,v in parts.items()},"models":{}}
    fitted={};scores={};train=parts["train"];cal=parts["calibration"];val=parts["validation"];test=parts["test"]
    for name in MODELS:
        x=cap_training(train,rbf_cap,seed) if name in {"numeric_svm","balanced_rbf_svm"} else train
        model=make_model(name,seed).fit(x[columns(name)],x.target)
        fitted[name]=Calibrated(model,columns(name)).fit_calibration(cal)
        p=fitted[name].predict(val)
        t=choose_threshold(val.target,p)
        scores[name]={"validation":p}
        result["models"][name]={"training_rows_used":len(x),"features":columns(name),
                                  "threshold_selected_on_validation":t,"validation":metrics(val.target,p,t),
                                  "calibrator_slope":float(fitted[name].calibrator.coef_[0,0])}
    selected=min(MODELS,key=lambda n:(-result["models"][n]["validation"]["average_precision"],n))
    # Test is first scored after all model/threshold choices are locked.
    for name in MODELS:
        p=fitted[name].predict(test);scores[name]["test"]=p
        t=result["models"][name]["threshold_selected_on_validation"]
        result["models"][name]["test"]=metrics(test.target,p,t)
        result["models"][name]["test_at_fixed_0_5"]=metrics(test.target,p,.5)
    p0=np.full(len(test),train.target.mean())
    result["prevalence_baseline_test_at_0_5"]=metrics(test.target,p0,.5)
    scores["prevalence"]={"test":p0}
    result["selected_by_validation_ap"]=selected
    p=scores[selected]["test"];threshold=result["models"][selected]["threshold_selected_on_validation"]
    result["selected_test_bootstrap"]=clustered_bootstrap(test.target,p,test.patient_nbr,seed,bootstrap_reps)
    result["selected_test_subgroup_audit"]=subgroup_audit(test,p,threshold)
    result["selected_test_calibration_bins"]=calibration_bins(test.target,p)
    # Permute raw selected input columns on validation only; small capped sample for performance.
    sample=val.sample(n=min(1200,len(val)),random_state=seed).reset_index(drop=True)
    base=average_precision_score(sample.target,fitted[selected].predict(sample))
    rng=np.random.default_rng(seed);importance=[]
    for c in columns(selected):
        altered=sample.copy()
        altered[c]=rng.permutation(altered[c].to_numpy())
        value=average_precision_score(sample.target,fitted[selected].predict(altered))
        importance.append({"feature":c,"validation_ap_drop":float(base-value)})
    result["selected_validation_permutation"]=sorted(importance,key=lambda d:-d["validation_ap_drop"])
    return result,scores
