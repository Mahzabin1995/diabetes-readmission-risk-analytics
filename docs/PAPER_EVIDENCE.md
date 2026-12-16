# Publication evidence and interpretation

Supplied 27-page article, printed pp. 1830–1856. Full source title and five authors verified on PDF. Publication 30 December 2024. DOI indexed at https://doi.org/10.31150/ajebm.v7i12.4669; DOI resolver could not be opened here, so DOI described as indexed rather than verified publisher landing page. Journal homepage https://www.globalresearchnetwork.us/index.php/ajebm ; PDF specifies CC BY 4.0. The following is a paraphrased evidence map, not a reproduced article.

| Section/page | Content | Companion response |
|---|---|---|
| Abstract / introduction, 1830–1833 | Recorded early readmission in diabetes and utilization burden, multiple ML methods named | Transparent comparative methods, no actual prevention claim |
| Literature, 1833–1836 | Prior readmission and predictive analytics literature | Context, direct data source citation |
| Materials and Methods, 1836–1840 | Quantitative supervised SVM, numerical features, 70/30 stratified split | Separate 7-feature SVM comparator; grouped 4-way split and new candidates |
| Conceptual framework and dataset, 1840–1842 | Demographic, clinical, utilization and medication factors; UCI source | Schema map, categorical groups, subgroup audit |
| Results Fig. 1–4, 1843–1846 | Illustrative association plots | Paper claims kept distinct; new synthetic results do not reproduce observational findings |
| Results Fig. 5, 1847 | SVM predicted class frequency strongly negative | Accuracy vs minority-class measures |
| Results Fig. 6, 1848 | SVM ROC and approximate AUROC 0.47 | Preserve below-chance value; calibrated independent evaluation |
| Results Fig. 7, 1849 | Confusion heatmap, low positive sensitivity; no exact cells shown | New confusion matrix for independently run data only |
| Discussion/conclusion, 1850–1853 | Feature associations, model limitations, business relevance, further work | Extended features, class weighting and calibrated metrics; hypothetical resource scenario only |

## Exact reported modeling details

- Dataset: Diabetes 130-US hospitals for 1999–2008 (UCI), over 100,000 encounter rows. Paper states 49 independent variables and outcome; UCI metadata lists 47 feature variables plus IDs/target.
- Original proposed workflow: clean/encode/scale and EDA, seven numerical predictors selected (time in hospital, number of prior inpatient/emergency/outpatient encounters, number medications/lab procedures/diagnoses), SVM development, ROC-AUC, confusion matrix, F1/recall, interpretation and limits.
- Binary target as recorded <30 vs rest. Encounter and patient identifiers dropped; no patient-level split documentation. Train 70%, test 30% stratified stated; exact seed, group disjointness, row counts, missing value strategy, kernel, hyperparameters, calibration procedure and executable code absent.
- Abstract names logistic regression, random forest, SVM and gradient boosting; actual results detail SVM, not a numeric multi-model comparison. Do not fabricate values for other models.

## Reported descriptive figures

The text describes age-group readmission around 13.9% for [20–30), lower in younger children, around 10–12% in several middle-age groups (p. 1843). Prior inpatient visits correlate with reported readmission (p. 1844), including high rates in sparsely populated extreme categories; rates up to 100% in rare categories explicitly noted as potentially unstable. Stay 1–2 days around 8–10%, some length-of-stay categories >14% (p. 1845). Recorded insulin changed categories around 14% down and 13% up (p. 1846), with confounding likely; no causal or pharmacological advice follows. Figure descriptions are reported associations, not independent verified estimates or actionable clinical rules. Do not infer denominators, p-values or medical intervention effects from charts.

## SVM results and important correction

Fig. 6 and text explicitly state AUROC approximately **0.47**. The prose calls it slightly higher than random, but 0.47 is below 0.5. It indicates near-chance/slightly below-chance ranking in that reported evaluation, not high discrimination. Fig. 7 is a confusion heatmap without printed exact integer values; the article describes many negatives and weak positive sensitivity. No exact cell counts, F1, recall or class-specific metrics can be truthfully reconstructed. The abstract's broad favorable characterization must not override the more specific reported results. Avoid invented performance estimates.

The paper acknowledges limitations of selected features, computation, class imbalance and lack of external validation. Its prevention/cost discussion is motivation rather than measured expenditure, identified preventable events or a randomized evaluation of intervention. The companion's separate new methodology does not establish that reported paper performance improved on the historical UCI cohort unless a proper actual dataset experiment is conducted and compared under equivalent conditions.
