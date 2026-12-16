import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from readmit import data, evaluation, models,scenario
from readmit.run import run


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=data.simulate(42,120)
    def test_deterministic(self):
        pd.testing.assert_frame_equal(self.raw,data.simulate(42,120))
    def test_labels(self):
        r=self.raw.iloc[:3].copy()
        r["discharge_disposition_id"]="1";r["readmitted"]=["<30",">30","NO"]
        f,a=data.prepare(r)
        self.assertEqual(list(f.target),[1,0,0])
        self.assertEqual(a["eligible_rows"],3)
    def test_exclusions(self):
        r=self.raw.iloc[:7].copy()
        r["discharge_disposition_id"]=["11","13","14","19","20","21","1"]
        f,a=data.prepare(r)
        self.assertEqual(a["excluded_death_hospice"],6)
        self.assertEqual(len(f),1)
    def test_unknown_label(self):
        r=self.raw.copy();r.loc[0,"readmitted"]="unknown"
        with self.assertRaises(ValueError):data.prepare(r)
    def test_duplicate(self):
        r=pd.concat([self.raw,self.raw.iloc[:1]])
        with self.assertRaises(ValueError):data.prepare(r)
    def test_missing_id(self):
        r=self.raw.copy();r.loc[0,"patient_nbr"]="?"
        with self.assertRaises(ValueError):data.prepare(r)
    def test_invalid_count(self):
        r=self.raw.copy();r.loc[0,"number_inpatient"]=-3
        with self.assertRaises(ValueError):data.prepare(r)
    def test_missing_imputation_marker(self):
        r=self.raw.iloc[:2].copy();r["discharge_disposition_id"]="1"
        r["number_inpatient"]=r["number_inpatient"].astype(str)
        r.loc[r.index[0],"number_inpatient"]="?"
        f,_=data.prepare(r)
        self.assertTrue(np.isnan(f.iloc[0].number_inpatient))
    def test_diagnosis(self):
        self.assertEqual(data.diagnosis_bin("250.02"),"250_diabetes_code")
        self.assertEqual(data.diagnosis_bin("V58"),"V_code")
        self.assertEqual(data.diagnosis_bin("nan"),"unknown")
    def test_csv_fixture(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"fixture.csv";r=self.raw.iloc[:3].copy()
            r["discharge_disposition_id"]="1";r["A1Cresult"]="None";r.to_csv(p,index=False)
            raw,m=data.load_csv(p)
            self.assertEqual(len(m["file_sha256"]),64)
            f,_=data.prepare(raw);self.assertEqual(f.A1Cresult.tolist(),["None"]*3)
    def test_partitions(self):
        f,_=data.prepare(self.raw)
        p=data.partition(f)
        ids=[set(x.patient_nbr) for x in p.values()]
        for i,a in enumerate(ids):
            for b in ids[i+1:]:self.assertFalse(a&b)
        self.assertEqual(sum(len(x) for x in p.values()),len(f))
    def test_bad_patient_count(self):
        with self.assertRaises(ValueError):data.simulate(42,1)


class MetricsTests(unittest.TestCase):
    def test_perfect(self):
        m=evaluation.metrics([0,1,0,1],[0.,1.,0.,1.])
        self.assertEqual((m["auroc"],m["average_precision"],m["brier"],m["f1"]),(1.,1.,0.,1.))
    def test_majority(self):
        m=evaluation.metrics([0,0,0,1],[.1,.1,.1,.1])
        self.assertEqual(m["accuracy"],.75);self.assertEqual(m["recall"],0)
        self.assertEqual(m["auroc"],.5)
    def test_threshold(self):
        t=evaluation.choose_threshold([0,1,0,1],[.1,.4,.2,.35])
        self.assertEqual(t,.35)
    def test_invalid(self):
        with self.assertRaises(ValueError):evaluation.metrics([0,1],[.1,2.])
    def test_bins(self):
        b=evaluation.calibration_bins([0,1],[0,1])
        self.assertEqual(sum(r["n"] for r in b),2)
        self.assertEqual(b[-1]["bin"],9)
    def test_cluster_bootstrap(self):
        y=[0,1,0,1,0,1,0,1]
        c=evaluation.clustered_bootstrap(y,y,["a","a","b","b","c","c","d","d"],reps=20)
        self.assertEqual(c["auroc_95_percentile_interval"],[1.,1.])
    def test_small_group_suppression(self):
        f=pd.DataFrame({"target":[0,1,0,1],"age":["a"]*4,"race":["r"]*4,"gender":["g"]*4})
        self.assertEqual(evaluation.subgroup_audit(f,[.1,.9,.2,.8],.5),[])


class ModelTests(unittest.TestCase):
    def test_no_leakage_columns(self):
        for name in models.MODELS:
            self.assertFalse(set(models.columns(name))&set(data.IDS+data.AUDIT+["target","readmitted","discharge_disposition_id"]))
    def test_training_cap(self):
        f,_=data.prepare(data.simulate(42,200));p=data.partition(f)
        subset=models.cap_training(p["train"],100,42)
        self.assertEqual(len(subset),100)
        self.assertTrue(set(subset.encounter_id)<=set(p["train"].encounter_id))
    def test_test_labels_cannot_affect_choice(self):
        f,_=data.prepare(data.simulate(42,200));p=data.partition(f)
        a,_=models.evaluate(p,42,8000,10)
        p["test"]=p["test"].copy();p["test"]["target"]=1-p["test"]["target"]
        b,_=models.evaluate(p,42,8000,10)
        self.assertEqual(a["selected_by_validation_ap"],b["selected_by_validation_ap"])
        for name in models.MODELS:
            self.assertEqual(a["models"][name]["threshold_selected_on_validation"],b["models"][name]["threshold_selected_on_validation"])


class ScenarioTests(unittest.TestCase):
    def test_arithmetic(self):
        r=scenario.illustration(100,20,100,5000,.1)
        self.assertEqual(r["hypothetical_avoided_event_expectation"],2)
        self.assertEqual(r["hypothetical_net"],0)
        with self.assertRaises(ValueError):scenario.illustration(1,2)


class IntegrationTests(unittest.TestCase):
    def test_run(self):
        cfg={"seed":42,"synthetic_patients":240,"rbf_training_cap":8000,"bootstrap_replicates":10}
        with tempfile.TemporaryDirectory() as t:
            out=Path(t)/"demo"; r=run(out,cfg)
            self.assertIn(r["evaluation"]["selected_by_validation_ap"],models.MODELS)
            self.assertEqual(r["manifest"]["provenance"]["mode"],"synthetic_only")
            for f in ("report.json","roc.png","precision_recall.png","calibration.png","confusion.png","permutation_importance.png","aggregate_model_metrics.csv","validation_feature_importance.csv","aggregate_subgroup_audit.csv","calibration_bins.csv","paper_reported_evidence_separate.json"):
                self.assertGreater((out/f).stat().st_size,0)
            j=json.loads((out/"report.json").read_text())
            self.assertEqual(j["cohort"]["eligible_rows"],r["cohort"]["eligible_rows"])
            self.assertNotIn("patient_nbr",(out/"aggregate_model_metrics.csv").read_text())
            with self.assertRaises(FileExistsError):run(out,cfg)
    def test_uci_adapter_pipeline_with_fictional_fixture(self):
        cfg={"seed":42,"synthetic_patients":240,"rbf_training_cap":8000,"bootstrap_replicates":10}
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"fixture.csv";data.simulate(42,240).to_csv(p,index=False)
            r=run(Path(t)/"demo",cfg,p)
            self.assertEqual(r["manifest"]["provenance"]["mode"],"local_uci_csv_user_supplied")
            self.assertEqual(r["manifest"]["provenance"]["file_sha256"],data.sha256(p))


if __name__=="__main__":
    unittest.main()
