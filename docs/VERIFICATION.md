# Actual local verification (December 16, 2026)

Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, Matplotlib 3.10.8. Dependencies already available. No actual UCI record file present; no external dataset downloaded. The whole default test/run path used synthetic data; local real-data-schema path was separately tested with fictional CSV fixture.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m readmit.run --synthetic --output runs/demo
python -m compileall -q readmit tests
```

25 tests passed: reproducibility, label mapping, discharge exclusions, identity duplicates/missing, invalid labels/counts, missing markers, diagnosis grouping, CSV literal lab category, patient-disjointness, metric and threshold definitions, clustered bootstrap, suppression, no leakage columns, training cap, test-label mutation invariance of choice, scenario arithmetic, default and local CSV fixture integration. Coverage.py not installed, so no numeric coverage asserted.

## Actual default synthetic run (seed 42)

Raw 3,591 fictional encounters; 68 death/hospice fictional codes removed; 3,523 eligible rows across 1,786 fictional patients; 517 positive simulated labels (14.675%). Four groups:

| Partition | Encounter rows | Fictional patients | Positive labels |
|---|---:|---:|---:|
| Train | 2,102 | 1,071 | 312 |
| Calibration | 346 | 179 | 53 |
| Validation | 359 | 178 | 56 |
| Test | 716 | 358 | 96 |

No repeated patient across groups; all six candidates trained on 2,102 train rows, RBF cap not binding here. Validation AP selects balanced linear SVM (validation AP 0.37282, close to logistic 0.37251). The test is not used to change this choice.

| Candidate | Test AUROC | Test AP | Recall | F1 | Brier |
|---|---:|---:|---:|---:|---:|
| Numeric RBF SVM | 0.55709 | 0.20632 | 0.43750 | 0.25455 | 0.11526 |
| Balanced RBF SVM | 0.64078 | 0.25053 | 0.27083 | 0.28108 | 0.11199 |
| Linear SVM (selected) | 0.68990 | 0.31217 | 0.52083 | 0.33223 | 0.10786 |
| Logistic | 0.69010 | 0.31116 | 0.54167 | 0.33016 | 0.10808 |
| Forest | 0.66823 | 0.25914 | 0.38542 | 0.30579 | 0.11074 |
| Gradient boosting | 0.68091 | 0.28771 | 0.62500 | 0.31169 | 0.10897 |
| Constant training prevalence (fixed 0.5) | 0.50000 | 0.13408 | 0.00000 | 0.00000 | 0.11631 |

Learned thresholds chosen by validation F1. Logistic has slightly higher test AUROC; gradient boosting higher recall; selected linear SVM highest test AP among candidates in this single run, not a universal superiority claim. At validation threshold 0.17644 for linear SVM: TN=465, FP=155, FN=46, TP=50; precision 0.24390, specificity 0.75, accuracy 0.71927, ECE 0.02959, 205 flagged encounters. At fixed 0.5: recall 0.0625, accuracy 0.87151, TP 6, FN 90, FP 2, TN 618. Constant baseline accuracy 0.86592 despite zero sensitivity.

Patient-cluster bootstrap (200 requested and valid) 95% percentile intervals for selected fixed predictions: AUROC [0.63610,0.75207], AP [0.23300,0.41760]. Nine subgroup rows met support criteria; no certification of equity. Highest validation permutation AP drop number_inpatient (~0.16456), then number_emergency (~0.06802), consistent with imposed synthetic generator associations, not discovered clinical effects. Threshold, predictions and results only for fictional data. Do not contrast these with article AUROC as real improvement on the same dataset.

Hypothetical scenario, fixed flagged 205, retrospective TP 50, assumed arbitrary follow-up/event costs 100/5000, assumed preventable fraction 0.02/0.10/0.20: hypothetical net -15,500/4,500/29,500 currency units. No actual intervention, expenditure or measured prevention.

## Artifacts and pending work

Report JSON, 4 aggregate CSVs, 5 PNGs and separate paper evidence JSON created, checked nonempty and PNG integrity checked. No per-patient output or weights. Small test fixture used for UCI CSV adapter; the actual 101,766-row dataset run remains pending. No true historical model replication, external/temporal/site validation, deployment readiness, clinical benefit, original paper exact metric table, actual financial impact, formal fairness evaluation or GitHub push verified. No individual paper role assignment beyond coauthorship.
