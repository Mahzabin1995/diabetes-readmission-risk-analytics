# AI-Driven Readmission Analytics for Healthcare Utilization

**Reproducible research companion: patient-disjoint evaluation, calibrated classification and retrospective business analytics**

This project explores the challenge of predicting the recorded early readmission label in a historical diabetic-encounter dataset. It translates the research publication's SVM baseline and its identified class-imbalance limitations into a transparent, independently developed comparative workflow with richer features, calibration, model selection, uncertainty, explainability and privacy-conscious aggregate outputs.

> Research use only. This is newly developed companion software, not the original authors' historical code. Default experiment uses fictional encounters. No independently measured clinical outcome, prevention effect, hospital cost saving or original-paper improvement is claimed. Do not use this software for diagnosis, patient triage, treatment, care allocation or real healthcare decisions.

## Research spotlight: Mahzabin Binte Rahman

**Mahzabin Binte Rahman — Student Researcher, Trine University**, is the fourth-listed coauthor of the published 2024 study. The article's affiliation line lists a Master's of Science in Business Analytics, Trine University, USA, and a Master of Business Administration, San Francisco Bay University, USA. The study connects predictive modeling with healthcare utilization and resource-management questions, an important research direction for business analytics.

Her participation in the collaborative publication is a documented contribution to exploring a difficult and consequential analytics problem. The study's candidly reported SVM performance limitations motivate stronger, reproducible follow-up comparisons. The independent software companion enables a reader to investigate more rigorous evaluation practices while preserving the paper's actual evidence and all authors' credit.

- [Researcher GitHub](https://github.com/Mahzabin1995) — profile supplied by requester.
- [Researcher Google Scholar](https://scholar.google.com/citations?user=2YdyhAoAAAAJ&hl=en) — supplied by requester.
- [Article DOI](https://doi.org/10.31150/ajebm.v7i12.4669) — indexed DOI; resolver was not accessible in this development environment.
- [Journal homepage](https://www.globalresearchnetwork.us/index.php/ajebm)

Individual original coding, architecture, analysis and writing roles are not assigned by the supplied paper. See [contribution and software provenance](docs/CONTRIBUTIONS.md).

## Publication

Shokran, M., Islam, M. S., Yasin, M., Rahman, M. B., & Ferdousi, J. (2024).
*AI-Driven Business Analytics for Early Prediction and Prevention of High-Cost Healthcare Utilization*.
American Journal of Economics and Business Management, 7(12), 1830–1856.
Published 30 December 2024 (received 5 November, revised 25 November, accepted 15 December).
Indexed DOI: 10.31150/ajebm.v7i12.4669.

### Research significance

- Early recorded hospital readmission is a relevant historical outcome for retrospective utilization research; it is not equivalent to preventable readmission or actual financial cost.
- Class imbalance can make majority-class accuracy misleading, motivating AUROC, average precision, recall, precision, F1, calibration and uncertainty.
- Repeated encounters for a patient require patient-disjoint partitions to avoid information overlap across model development and evaluation.
- Retrospective scores, even if discriminative, cannot establish that intervention changes outcomes. Future clinical and economic validation requires appropriate study designs and oversight.

## Original study and new companion

| Article | Independent implementation |
|---|---|
| UCI Diabetes 130-US Hospitals, 1999–2008; >100,000 encounters | Named UCI source documented; local CSV adapter implemented and fixture-tested; default independently generated fictional encounters |
| Seven numerical predictors: time in hospital, inpatient, emergency, outpatient, medications, labs, diagnoses | Seven-feature unweighted RBF SVM paper-inspired comparator, plus expanded feature candidates |
| SVM and stratified 70/30 split described; abstract lists other models | 6 trained candidates: numerical RBF SVM, balanced RBF SVM, balanced linear SVM, logistic regression, random forest, histogram gradient boosting |
| Paper Figure 6 reports AUROC ~0.47; majority-negative classification in Fig. 7 | Separate source-evidence JSON; independent patient-level 60/10/10/20 train/calibration/validation/test and held-out reporting |
| Demographic, utilization, medication associations | Coarse diagnosis categories, medication/lab/admin features and subgroup audit, no direct protected attributes as predictors |
| Business discussion of prevention and cost | Hypothetical retrospective arithmetic, no actual cost/prevention effect |

The original source CSV is identifiable and public, but exact paper cohort exclusions, group separation, training sample counts, SVM kernel/hyperparameters, seed, calibration method, raw predictions, complete model comparisons and original code are not supplied. No exact reproduction claimed.

## Companion architecture

```mermaid
flowchart TD
  D["Fictional encounters OR authorized local UCI CSV"] --> V["Validate schema and label; cohort eligibility"]
  V --> G["Patient-disjoint 60 / 10 / 10 / 20 partition"]
  G --> T["Training groups: impute · scale · encode"]
  T --> M["6 candidate models"]
  G --> C["Independent calibration groups"]
  M --> S["Separate sigmoid probability calibration"]
  C --> S
  G --> H["Validation groups"]
  S --> E["Model by validation AP · threshold by validation F1"]
  H --> E
  G --> X["Untouched patient-held-out test"]
  E --> X
  X --> A["ROC · PR · calibration · confusion · clustered interval"]
  H --> P["Validation permutation importance"]
  X --> F["Suppressed subgroup audit · aggregate outputs only"]
  R["Paper source evidence"] --> J["Separate paper-reported result JSON"]
```

No deep learning or novel neural architecture is claimed. Training, calibration, validation choice and test assessment are explicitly separated; the default run does not access external data.

## Dataset and offline execution

**Official public dataset:** [Diabetes 130-US Hospitals for Years 1999–2008 (UCI)](https://archive.ics.uci.edu/dataset/296/diabetes%2B130-us%2Bhospitals%2Bfor%2Byears%2B1999%2B2008), dataset DOI [10.24432/C5230J](https://doi.org/10.24432/C5230J). UCI reports 101,766 encounters and 47 features, with 2 ID fields and target separately, historical US hospital data and CC BY 4.0 license. It contains sensitive demographic characteristics. The actual paper describes 49 independent variables, which is consistent with a different column-counting convention including IDs; do not equate that number with the model's seven features.

The local adapter expects original extracted `diabetic_data.csv` with required fields, preserves literal "None" lab categories and retains IDs only internally for group splitting, never as features. It is tested on generated CSV fixtures, not the original downloaded dataset. Source data should be obtained separately, attributed, and kept private/local even if public release is licensed. The real UCI file was not present in this workspace and was not trained. Visit the data source to download authorized data; no downloader runs inside the project.

### Synthetic demonstration (offline)

Python 3.12 tested; dependencies pinned. No API, external network, paid platform or original dataset needed after setup.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m readmit.run --synthetic --config config/demo.json --output runs/demo
```

For a separately authorized local UCI file:

```bash
python -m readmit.run --uci-csv data/raw/diabetic_data.csv --config config/demo.json --output runs/uci_research
```

This path is schema/fixture-tested; it does not guarantee full-UCI runtime or result. It records SHA-256 of user-supplied input and produces aggregates, but does not certify input authenticity. Use a new output folder each run. Never publish raw or derived patient-level data, actual identifiers, model weights or labels. For air-gapped installation, prepare compatible wheels on an approved environment and transfer them for `python -m pip install --no-index --find-links wheelhouse -r requirements.txt`.

## Data processing and training

- Target 1 = literal UCI `<30`; 0 = `>30` or `NO`. It is the recorded readmission class, not adjudicated preventability, mortality or financial spending.
- Reject missing identifiers, duplicates, unknown targets, malformed counts and invalid time-in-hospital range. Exclude recorded death/hospice discharge codes 11, 13, 14, 19–21 as a documented companion cohort choice; original exclusions not specified. Other discharge types retained, no claim of complete readmission eligibility or clinical adjudication. Check distributed IDS_mapping.csv when conducting real research.
- The prediction origin is the end of the index encounter (discharge-era data). Length of stay, medication changes and current encounter treatment features are not early-admission facts. Exclude discharge disposition from predictors; use only eligibility filter.
- Primary enhanced features: seven numerical hospital/utilization measures; ten categorical fields (insulin, change, diabetesMed, A1Cresult, max_glu_serum, admission type and source, 3 diagnosis groups). Median imputation and standardization training-only; one-hot categorical encoding with unknown levels ignored. Age, race, gender are not predictors, only aggregate subgroup audit. Omitting direct attributes does not guarantee fairness.
- Patient-level 60% train, 10% calibration, 10% validation, 20% test (percentages apply to unique patients via one seeded permutation; encounter ratios may differ). No label-stratification claim; verify realized prevalence and both classes. No encounter-level random split, no leakage from IDs.
- SVM RBF C=1/gamma=scale, balanced enhancement; LinearSVC C=1 class-weighted; logistic C=1 weighted; forest 120 trees/min leaf 8, balanced subsample; HistGradientBoosting 100 iterations/max leaves 15/min leaf 20, weighted, no internal row-random early stopping. Fit every candidate on training only; RBF capped at 8,000 stratified training encounters for large input, explicit count reported.
- Post-fit sigmoid (logistic regression on raw classifier score) fit on calibration patients only. Select model by validation average precision, select each threshold by validation F1 (largest tied threshold). Test model metrics at selected threshold and fixed 0.5. No test-guided selection or re-fit. No clinical cutoff is established.

See [technical design](docs/TECHNICAL_DESIGN.md) and [dataset documentation](data/README.md) for complete feature descriptions and data lineage.

## Actual synthetic run

Default generated 3,591 encounter rows from 1,800 fictional patients; after excluded discharge codes, 3,523 eligible encounters among 1,786 fictional patients. Split: 2,102 train, 346 calibration, 359 validation, 716 test. The validation-selected candidate was balanced linear SVM, test AUROC 0.68990, AP 0.31217, F1 0.33223 and recall 0.52083 at validation-selected threshold. **25 local tests passed.** These values are independent synthetic results and cannot be compared directly with the paper's historical SVM AUROC near 0.47; actual UCI data run remains pending. The test set has 96 recorded positive synthetic labels, and the chosen threshold flags 205 cases (50 true positives, 155 false positives, 46 false negatives). At the fixed 0.5 threshold the same model has lower recall (0.0625), demonstrating the difference between discrimination, threshold decisions and class imbalance. No claim of clinical adequacy.

See [actual verification](docs/VERIFICATION.md) for all candidates, calibration, clustered intervals, limits, and reported hypothetical costs.

## Artifacts

- `report.json`: manifest, aggregate cohort/split counts, model metrics, threshold, aggregate uncertainty and subgroup audit, hypothetical scenario.
- `aggregate_model_metrics.csv`: validation/test/fixed-threshold aggregate metrics.
- `validation_feature_importance.csv`: validation-only permutation AP drops (no causal effects).
- `aggregate_subgroup_audit.csv`: age/gender/race aggregate rows only if minimum support (n≥50 and both label classes ≥10 encounters); no rare-cell counts emitted. No conclusion of fairness.
- `calibration_bins.csv`: test reliability bins for selected model.
- `roc.png`, `precision_recall.png`, `calibration.png`, `confusion.png`, `permutation_importance.png`: five actual generated charts. Real data aggregates should be reviewed for release risk.
- `paper_reported_evidence_separate.json`: source-level published evidence, never used for training.

The workflow exports no individual prediction records, IDs, personal information or model weights. Internal historical data are processed in memory only. In real-data mode this is not a certified anonymizer; output review is still required. Even aggregates can be sensitive.

## Interpretation boundaries

- Article Section 6 Figure 6 and text (p. 1848) report AUROC about 0.47, mathematically below 0.5; p. 1849 confusion figure does not print exact cell counts. Do not claim an unsupported high-accuracy original model.
- Historical UCI data may be stale, omit out-of-network readmissions and have selection/reporting biases; no available hospital/time holdout in this implementation. Patient disjointness is not temporal/site/external validation.
- Calibration and F1 threshold are research procedures, not triage or treatment decisions. False negatives and false positives matter; no threshold is recommended for care.
- Hypothetical resource scenario assumes event cost, follow-up cost and unknown preventable fraction; neither clinical prevention nor savings is measured.
- No causality, prospective effectiveness, clinical readiness, fairness certification, clinical safety, deployment or HIPAA compliance is asserted.

## Citation and acknowledgments

Please cite all original authors using [CITATION.bib](CITATION.bib) and separately cite the [UCI dataset](https://doi.org/10.24432/C5230J) and its associated publication when used. The paper's CC BY 4.0 license and UCI's data license do not establish licensing of new companion software. License only with actual rights-holder approval. Keep all original and new software contribution records truthful.
