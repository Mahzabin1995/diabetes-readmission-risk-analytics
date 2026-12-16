# Dataset documentation

## Original study's source (confirmed)

Diabetes 130-US Hospitals for Years 1999-2008, UCI Machine Learning Repository dataset 296:
- https://archive.ics.uci.edu/dataset/296/diabetes%2B130-us%2Bhospitals%2Bfor%2Byears%2B1999%2B2008.
- Dataset DOI https://doi.org/10.24432/C5230J.
- Dataset citation: Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). Diabetes 130-US Hospitals for Years 1999-2008 [Dataset]. UCI Machine Learning Repository.
- Associated paper: Strack et al. (2014), *Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records*, BioMed Research International, article 781670. https://doi.org/10.1155/2014/781670 .
- UCI lists CC BY 4.0, 101,766 instances, 47 feature columns, two distinct ID columns and one target. Data spans 1999–2008 at 130 US hospitals and integrated delivery networks, with encounters including a diabetes diagnosis, inpatient stay of one to 14 days, lab testing and medications. This is encounter-level data, not 101,766 unique patients.
- Download from official source's Download or diabetic_data.csv/IDS_mapping.csv listing on an authorized connected environment. Extract into ignored local data/raw/. Do not commit source rows even if sharing license permits; demographic fields can be sensitive. No real file was available/used here.

Paper explicitly names source but does not supply original row subset, excluded encounter counts, original patient identities partition, seed, exact split rows or saved training files. Its 70/30 stratified split is described, not a confirmed patient-group split. The article's 49 independent variables appear to count more columns than UCI's 47 features; IDs are excluded from predictors in the paper and this companion. The paper's seven baseline numerical variables are explicitly listed by name.

## UCI input columns and companion role

| Fields | Role and interpretation |
|---|---|
| encounter_id | Encounter key, check duplicates only, never predictor |
| patient_nbr | Repeat-patient grouping, never predictor or export |
| readmitted | Literal <30 positive, >30 and NO negative; not expenditure |
| time_in_hospital | Number of days in current encounter (1–14), available around discharge |
| number_inpatient, number_emergency, number_outpatient | Prior-year utilization counts |
| num_medications, num_lab_procedures, number_diagnoses | Current encounter intensity/counts |
| insulin | Source categorical recorded change/status, not a dosage |
| change, diabetesMed | Recorded medication-change and diabetes-medication flags |
| A1Cresult, max_glu_serum | Source lab-result categories; literal None preserved (not measured/no test) |
| admission_type_id, admission_source_id | Categorical administrative codes, not ordinal |
| diag_1, diag_2, diag_3 | ICD-9 codes mapped to coarse numeric hundred bins, 250 diabetes-code category, E/V prefix bins, unknown category |
| discharge_disposition_id | Eligibility filter only, not predictor |
| age, gender, race | Aggregate subgroup audit only; omitted from direct predictors |

All other features are ignored. Adapter reads a local CSV with string types and literal None retained, checks recognized missing markers, refuses duplicate encounter IDs and missing group IDs, validates target categories, integer nonnegative numeric fields and time-in-hospital range. Missing numeric values permitted only recognized markers; imputation fit on training only inside model pipelines. Unknown categorical values handled by encoding, code grouping maps nonnumeric unrecognized codes to unknown. This is a conservative custom schema adapter; users must confirm exact data mapping and limitations for real data.

The cohort excludes discharge IDs 11 (expired), 13/14 (hospice), 19/20/21 (expired variants) according to conventional mapping, verify original IDS_mapping.csv before further analysis. Unknown and other dispositions remain; this is a new modeling choice, not the original paper's exclusion proof or clinically exact eligibility. Transfers, competing risk, planned/unplanned readmissions and loss to follow-up are not fully adjudicated. Target strictly follows historical recorded <30 category, not an inferred exact day or comprehensive 30-day outcome. Cutoff is discharge-era observation; not an admission-time predictor.

## Independently generated demo

Default seed 42, 1,800 fictional patients with one to three fictional encounters each. Per-patient latent random variable drives correlated prior utilization; draw historical count-like variables via Poisson with arbitrary parameters, time in stay capped 1–14, synthetic medication and disease code categories, synthetic discharge categories including excluded ones. Bernoulli probability of fictional <30 event depends on generated prior inpatient/emergency counts, diagnoses, stay, medication-change flag and latent variable. Otherwise randomly assign >30 or NO. Generator does not model actual patient physiology, treatment effectiveness, actual readmission prevalence, or clinical population. It is deliberately structured so some synthetic associations are detectable; never present them as medical associations.

The default development run generated 3,591 encounters, 68 excluded, 3,523 eligible among 1,786 fictional patients with 517 positives. The four patient-disjoint subsets: 1,071/179/178/358 patients and 2,102/346/359/716 encounters. Counts differ from published source by design.

## Patient split and evaluation

Permute sorted unique eligible patient IDs using seeded RNG. Assign first floor(0.6N) train, next until floor(0.7N) calibration, next until floor(0.8N) validation, remainder test. This is group-random, not label-stratified or time/site held-out; rare outcome distributions verified and require both label classes in every set. Fit preprocessing and learner on train. For RBF only, cap stratified encounter sample to 8,000 within training patient groups (configurable) to avoid excessive kernel runtime; no held-out patients in train. Other models use all train rows. Calibration uses separate patient set; model and operating threshold choice uses validation; all final scoring uses test. No test re-selection or refitting.

## Data protection

No download path is built into model CLI. The optional `--uci-csv` adapter is fixture-tested using fictional CSV with correct structure; original file has not been run. It records file SHA-256 and local-source mode, but does not authenticate dataset. No patient-level predictions or trained weights written. Review all aggregates and graphs before external sharing; do not commit raw or derived patient-level artifacts. Small group suppression is not a complete privacy assurance.

## Paper evidence data

`paper_evidence.json` contains a short attributed record of the original study: source metadata, stated split, 7 predictors, approximate AUROC, unlabeled confusion figure and limitations. No paper metadata is fed into model fitting or used as synthetic ground truth.
