"""Local UCI CSV adapter and deterministic fictional encounter generator."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

NUM=["time_in_hospital","number_inpatient","number_emergency","number_outpatient",
     "num_medications","num_lab_procedures","number_diagnoses"]
CATS=["insulin","change","diabetesMed","A1Cresult","max_glu_serum","admission_type_id",
      "admission_source_id","diag_1","diag_2","diag_3"]
AUDIT=["age","gender","race"]
IDS=["encounter_id","patient_nbr"]
REQUIRED=IDS+NUM+CATS+AUDIT+["discharge_disposition_id","readmitted"]
EXCLUSION_CODES={11,13,14,19,20,21}
VALID_LABELS={"<30",">30","NO"}


def simulate(seed=42,patients=1800):
    if type(seed) is not int or not 0<=seed<2**32 or type(patients) is not int or not 100<=patients<=50000:
        raise ValueError("invalid seed or number of fictional patients")
    rng=np.random.default_rng(seed);rows=[]
    ages=[f"[{i}-{i+10})" for i in range(0,100,10)]
    for i in range(patients):
        latent=rng.normal(); age=rng.choice(ages,p=[.01,.02,.035,.065,.11,.165,.22,.20,.135,.04])
        gender=rng.choice(["Female","Male","Unknown/Invalid"],p=[.51,.485,.005])
        race=rng.choice(["Caucasian","AfricanAmerican","Hispanic","Asian","Other","?"],p=[.54,.25,.09,.05,.05,.02])
        visits=int(rng.integers(1,4))
        for _ in range(visits):
            prior=int(rng.poisson(np.exp(np.clip(.1+.55*latent,-2,2))))
            emergency=int(rng.poisson(np.exp(np.clip(-1+.45*latent,-3,2))))
            outpatient=int(rng.poisson(1.2))
            stay=int(np.clip(rng.poisson(3.6+.45*max(0,latent))+1,1,14))
            diagnoses=int(np.clip(rng.poisson(5+.6*max(0,latent))+1,1,16))
            meds=int(np.clip(rng.poisson(12+stay*.7),1,65))
            labs=int(np.clip(rng.poisson(30+stay*2),1,130))
            insulin=str(rng.choice(["No","Steady","Up","Down"],p=[.36,.35,.20,.09]))
            change="Ch" if insulin in {"Up","Down"} or rng.random()<.25 else "No"
            adm=str(rng.choice([1,2,3,6],p=[.55,.2,.24,.01]))
            discharge=str(rng.choice([1,3,6,11,13,14],p=[.64,.15,.19,.006,.007,.007]))
            dx=[str(rng.choice(["250.02","401","428","414","585","786","V58","?"])) for _ in range(3)]
            logit=-3.6+.33*prior+.22*emergency+.11*diagnoses+.055*stay+.24*(change=="Ch")+.3*latent
            chance=1/(1+np.exp(-logit))
            label="<30" if rng.random()<chance else (">30" if rng.random()<.35 else "NO")
            rows.append({"encounter_id":str(len(rows)+1),"patient_nbr":f"synthetic-{i:05d}",
                         "time_in_hospital":stay,"number_inpatient":prior,"number_emergency":emergency,
                         "number_outpatient":outpatient,"num_medications":meds,"num_lab_procedures":labs,
                         "number_diagnoses":diagnoses,"insulin":insulin,"change":change,
                         "diabetesMed":str(rng.choice(["Yes","No"],p=[.85,.15])),
                         "A1Cresult":str(rng.choice(["None","Norm",">7",">8"],p=[.72,.1,.08,.1])),
                         "max_glu_serum":str(rng.choice(["None","Norm",">200",">300"],p=[.87,.05,.05,.03])),
                         "admission_type_id":adm,"admission_source_id":str(rng.choice([1,7,17])),
                         "diag_1":dx[0],"diag_2":dx[1],"diag_3":dx[2],
                         "age":str(age),"gender":str(gender),"race":str(race),
                         "discharge_disposition_id":discharge,"readmitted":label})
    return pd.DataFrame(rows)


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()


def load_csv(path):
    """Read user-prepared local CSV, preserve literal 'None' lab category."""
    p=Path(path)
    if p.suffix.lower()!=".csv" or not p.is_file():raise ValueError("supply extracted diabetic_data.csv, not a URL/ZIP")
    raw=pd.read_csv(p,dtype=str,keep_default_na=False)
    return raw,{"mode":"local_uci_csv_user_supplied","file_sha256":sha256(p)}


def _clean_category(series):
    return series.fillna("Unknown").astype(str).str.strip().replace({"":"Unknown","?":"Unknown","nan":"Unknown"})


def diagnosis_bin(value):
    """Broad ICD-9 groups, deliberately not an asserted condition diagnosis."""
    s=str(value).strip()
    if s=="Unknown":return "unknown"
    if s[:1] in {"V","E"}:return s[0]+"_code"
    try:
        n=float(s)
        if not np.isfinite(n) or not 0<=n<1000: return "unknown"
        if 250<=n<251:return "250_diabetes_code"
        return f"numeric_{int(n)//100*100:03d}_{int(n)//100*100+99:03d}"
    except ValueError:return "unknown"


def prepare(raw):
    if not isinstance(raw,pd.DataFrame) or not set(REQUIRED).issubset(raw.columns) or raw.empty:
        raise ValueError("missing expected UCI schema columns")
    f=raw[REQUIRED].copy()
    for k in IDS:
        f[k]=_clean_category(f[k])
        if (f[k]=="Unknown").any():raise ValueError("missing identity keys")
    if f.encounter_id.duplicated().any():raise ValueError("duplicate encounter IDs")
    label=_clean_category(f.readmitted)
    if not label.isin(VALID_LABELS).all():raise ValueError("unexpected target labels")
    f["target"]=(label=="<30").astype(int)
    disposition=pd.to_numeric(f.discharge_disposition_id,errors="coerce")
    if disposition.isna().any() or not np.equal(disposition,np.floor(disposition)).all():
        raise ValueError("invalid discharge disposition code")
    f["__disposition"]=disposition
    excluded=f["__disposition"].isin(EXCLUSION_CODES)
    count=int(excluded.sum()); f=f.loc[~excluded].copy()
    if f.empty:raise ValueError("no eligible records")
    # Missing values allowed only as recognized markers, no silent conversion of arbitrary text.
    for c in NUM:
        t=_clean_category(f[c]); v=pd.to_numeric(t.replace("Unknown",np.nan),errors="coerce")
        if (v.isna() & (t!="Unknown")).any() or np.isinf(v.dropna()).any() or (v.dropna()<0).any() or not np.equal(v.dropna(),np.floor(v.dropna())).all():
            raise ValueError(f"malformed numerical field: {c}")
        if c=="time_in_hospital" and ((v.dropna()<1)|(v.dropna()>14)).any():raise ValueError("stay outside UCI schema")
        f[c]=v.astype(float)
    for c in CATS+AUDIT:
        f[c]=_clean_category(f[c])
    for c in ("diag_1","diag_2","diag_3"):f[c]=f[c].map(diagnosis_bin)
    out=f[IDS+NUM+CATS+AUDIT+["target"]].reset_index(drop=True)
    return out,{"raw_rows":len(raw),"excluded_death_hospice":count,"eligible_rows":len(out),
                "patients":int(out.patient_nbr.nunique()),"positives":int(out.target.sum()),
                "prevalence":float(out.target.mean()),"missing_numeric":{c:int(out[c].isna().sum()) for c in NUM}}


def partition(frame,seed=42):
    """One deterministic patient-level 60/10/10/20 partition; no row-level leak."""
    ids=np.array(sorted(frame.patient_nbr.unique()))
    if len(ids)<50:raise ValueError("at least 50 patients needed")
    ids=np.random.default_rng(seed).permutation(ids)
    a,b,c=int(.6*len(ids)),int(.7*len(ids)),int(.8*len(ids))
    parts={k:frame[frame.patient_nbr.isin(v)].copy().reset_index(drop=True)
           for k,v in zip(("train","calibration","validation","test"),(ids[:a],ids[a:b],ids[b:c],ids[c:]))}
    if any(p.target.nunique()!=2 for p in parts.values()):raise ValueError("each partition must contain both labels")
    return parts
