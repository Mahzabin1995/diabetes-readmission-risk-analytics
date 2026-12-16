# Methodology and technical design

## Article mapping

Sections 3.A–F (1837–1840) describe quantitative supervised 30-day readmission modeling using the historical UCI dataset, feature cleaning, seven numerical utilization/intensity features, scaling, binary encoding and stratified 70/30 train/test split. The SVM is the explicit methodological model. Sections 4–5 explain a conceptual relationship between demographics, clinical complexity, medication and utilization. Section 6 evaluates observational associations, SVM predicted labels, ROC and confusion matrix. The paper does not specify an executable model/kernel configuration. Our numerical RBF baseline is paper-inspired, not faithful original code. Other models and patient-level evaluation form a new extension.

## Candidate pipelines

All predictors exclude patient/encounter IDs, label, discharge disposition and protected audit variables. Seven numeric features for baseline, 17 for expanded raw features including 10 categorical fields. Median imputation with empty features kept (training-only), standardized numeric values, one-hot categories learned on train and unknown levels ignored. Categorical diagnosis bins reduce high-cardinality complexity; no clinical grouping claim. No oversampling; balanced nonuniform class weights are used for enhanced candidates. Raw numeric SVM is unweighted.

| Candidate | Configuration | Training scope |
|---|---|---|
| numeric_svm | RBF C=1, gamma scale, unweighted | 7 numerical only; training cap |
| balanced_rbf_svm | RBF C=1, gamma scale, balanced class weights | 17 raw fields; training cap |
| linear_svm | LinearSVC C=1, balanced, max_iter=5000, dual auto | All training rows |
| logistic | logistic C=1, balanced, max_iter=1000 | All training rows |
| forest | 120 trees, leaf minimum 8, balanced subsample, seed 42, one worker | All training rows |
| gradient_boosting | histogram gradient boost 100 iterations, max leaf 15, min leaf 20, balanced, no internal early stopping | All training rows |

SVM maximizes margin with penalized hinge-type classification loss; RBF allows nonlinear feature-space similarity. Ratio of classes motivates weighting but weighted scores are not probabilities. For SVM/decision candidates obtain decision_function; for probability-only models use clipped logit transform. Fit LogisticRegression(C=1) on 1-D raw scores from the calibration partition only (separate patient IDs). This learns a sigmoid mapping; the learned slope is logged. It is not an external clinical calibration guarantee. A negative slope can reverse score ranking; inspect it if encountered, do not hide it. SVC probability=True is deliberately not used to avoid internal non-group-aware probability estimation.

### Independent selection and assessment

For each candidate select primary threshold from validation precision-recall curve by maximal F1, largest threshold if tied. Select candidate by validation AP (ties sorted name). All test predictions are computed only after decisions locked. Test reports both selected threshold and fixed 0.5. Prevalence baseline probability is training mean, fixed 0.5; AUROC 0.5 and AP equals test prevalence when constant. No train/cal/test refit or test optimization.

AUROC = ranking discrimination; AP = average precision over recall increments (not trapezoidal PR AUC); Brier = mean squared probability error; ECE = count-weighted absolute difference between observed fraction and mean score for 10 equal-width bins. Calibration plots omit empty bins. Recall = TP/(TP+FN), specificity = TN/(TN+FP), precision = TP/(TP+FP), F1 harmonic mean, balanced accuracy averages class recalls; zero-denominator classification metrics return zero or null as documented by function. Confusion metrics define positive as recorded <30. Accuracy may look high under severe imbalance.

### Uncertainty

Fixed selected model and scores; sample patient clusters with replacement (200 replicates default), include each sampled cluster's full encounter records; compute AUROC and AP; skip one-class replicates; report percentile 2.5/97.5 intervals and valid count. This captures some sampling variability on fixed predictions but not training, feature selection, model selection, site heterogeneity or temporal shift. Do not use as external validation or a formal paired comparison.

### Interpretability and subgroup exploration

Permute single raw input field across a deterministic validation-only sample up to 1,200 encounters, compute decrease in AP of selected calibrated model. Negative importance can occur; correlated features and one shuffle make estimates noisy. No causal interpretation, no SHAP claim. Audit held-out age, gender and race groups; only emit rows with at least 50 encounters and 10 positive and 10 negative recorded labels. Report group discrimination, threshold metrics and calibration descriptively, not inferential fairness or clinical adequacy. Suppression alone is not privacy or fairness guarantee. No intersectional audit or group-specific threshold tuning.

### Hypothetical operations scenario

Flag count and retrospective TP count from selected test predictions. Assumptions: follow-up cost 100 fictional currency, event cost 5,000, fractions 0.02/0.10/0.20 of retrospective positives hypothetically avoidable. Hypothetical expectation = TP×fraction; net = expectation×event cost − flags×follow-up cost. Values depend entirely on unvalidated assumptions; no intervention, true preventability, costs or savings measured. Do not recommend an intervention, staffing, or selection policy from this arithmetic. Future impact research needs ethically governed prospective comparative evaluation and actual costs.

## Security and limitations

No network reads or downloads at runtime. Local CSV only, no external identifiers logged, output directory must be empty, no patient-level score exports or serialized estimators. Dependencies from authorized sources only. A local dataset fingerprint is provenance, not authenticity proof. Secure real-data handling, authorization, access control, retention, review and institutional approvals remain user's obligations. Original year range is historical, lack of time/site IDs and outcomes limits future generalizability. No production clinical system, discrimination certification, clinical decisions, external validation or prospective economic claims.

Official methodology references: https://scikit-learn.org/stable/modules/calibration.html ; https://scikit-learn.org/stable/modules/cross_validation.html ; UCI dataset DOI https://doi.org/10.24432/C5230J.
