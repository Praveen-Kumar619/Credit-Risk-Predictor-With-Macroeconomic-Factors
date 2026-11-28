# Course-concept and methodology audit

Audit date: 2026-10-12

## Scope and evidence reviewed

The audit checked all six source modules, raw/processed schema, chronological split files, saved preprocessors and estimators, validation/test predictions, metric tables, leakage/feature dictionaries, generated reports, and README. It also extracted and searched all 13 ML course PDFs in `C:/Users/HP/Desktop/AppDevPK/ML-Lab/ML-LAB` (Weeks 1-7 and 9-12, including the separate clustering and SVM notes). The course pack covers the requested numerical computing, preprocessing/regression, logistic/SGD/cost, decision-tree, clustering, and SVM material; Naive Bayes and KNN were audited because they were requested even though no dedicated PDF was found.

Implementation is authoritative where documentation disagrees. The saved data and training assertions confirm train 2007-2014, validation 2015-2016, and test 2017. `create_modeling_splits.py` and its generated report were stale (2015 / 2016-2017) and have been corrected.

## Decision table

| Concept | Existing implementation/evidence | Missing element | Practical benefit | Decision |
|---|---|---|---|---|
| NumPy arrays, vectorization, broadcasting, matrix operations | `numpy` arrays and vectorized thresholding/metric calculations are used throughout; sklearn/XGBoost consume sparse design matrices and perform the matrix optimization internally. | No hand-written matrix algebra or broadcasting demonstration. | A teaching reimplementation would not improve the study; current vectorization is efficient and appropriate. | **Already covered** |
| Missing values, categorical encoding, scaling | Training-fitted median imputation, explicit categorical `Missing`, one-hot encoding with unknown-category handling, and numeric standardization are in `build_preprocessor`. | None demonstrated for current features. | Prevents transform leakage and gives logistic regression a well-conditioned sparse design. | **Already covered** |
| Outliers | No automatic trimming; extreme income, DTI, balance, and utilization values remain. Tree models are insensitive to monotone scale, while logistic uses scaling. | Robust transforms/winsorization have not shown validation benefit. | Preserves genuinely high-risk borrowers and avoids arbitrary outcome-changing deletion. | **Already covered; leave unchanged** |
| Leakage and temporal preprocessing | Origination-only feature audit excludes post-outcome variables; transformers fit only on training. | Same-year final annual WDI values are not prediction-time-safe; stale split generator could recreate the wrong files. | Correct deployability assumptions and reproducibility. | **Implement**: prior-year macro sensitivity; fix split generator |
| Parametric methods; simple, multiple, polynomial regression | Multiple-predictor parametric classification is represented by logistic regression. Regression metrics/losses are not used because the target is binary. | No continuous target justifies linear/polynomial regression. | Adding them as classifiers would answer no research question and can produce invalid probabilities. | **Skip linear/polynomial regression** |
| Evaluation metrics | ROC-AUC, PR-AUC, precision, recall, F1, specificity, accuracy, Gini, Brier, confusion matrices, and calibration curves exist. | Classification log loss and uncertainty for tiny macro deltas were absent. | Evaluates probability quality and prevents overinterpretation of changes around 0.001. | **Implement**: log loss and paired bootstrap intervals |
| Logistic regression, sigmoid, log-odds, maximum likelihood | `LogisticRegression` implements sigmoid/log-odds and minimizes regularized weighted log loss. Saved `C=0.01`, `lbfgs`, balanced class weights. | Objective/optimizer/coefficients were under-documented. `lbfgs` is quasi-Newton, not plain gradient descent or SGD. | Makes the baseline reproducible and interpretable without a fragile from-scratch solver. | **Implement documentation/exports; model already covered** |
| Gradient descent and SGD | XGBoost uses gradient boosting; logistic uses L-BFGS. Neither is an SGD logistic classifier. | No incremental/out-of-core requirement; current fits are fast and in memory. | SGD would mainly trade convergence stability for streaming scale that this project does not need. | **Skip SGD classifier** |
| Classification log loss, regression losses, regularization | Logistic and XGBoost internally optimize classification losses; logistic is L2-regularized through finite `C`; tree depth/leaf constraints and XGBoost shrinkage regularize tree models. | Log loss was not reported; MSE/MAE are irrelevant without a continuous outcome. | Adds a proper probability scoring rule while avoiding irrelevant regression loss reporting. | **Implement log loss; skip regression losses** |
| Bayes theorem and Naive Bayes | Probability interpretation relies on conditional risk, but there is no Naive Bayes estimator. | Mixed continuous/one-hot features are correlated (grade/sub-grade/rate, paired FICO bounds), violating the comparison's main independence premise. | A standalone NB score would be a syllabus baseline, not a credible answer to macro lift. | **Skip** |
| KNN and distance measures | No KNN. Scaling exists, but the encoded space is high-dimensional, mixed, sparse, and includes correlated/redundant fields. | No local-neighborhood research question; full-scale prediction would be costly. | Avoids poor distance geometry and expensive inference on roughly 500k rows. | **Skip** |
| ID3, C4.5, entropy, information gain, gain ratio | Not implemented. Random Forest uses sklearn decision trees; that does not establish ID3/C4.5. XGBoost also uses trees but not those teaching algorithms. | No need for separate ID3/C4.5 or gain-ratio implementation. | Prevents misleading claims and redundant algorithms. | **Skip** |
| CART, Gini impurity, pruning | Random Forest's base estimators use CART-style Gini splits and depth/leaf constraints internally. | Ensembles do not provide a single readable global rule set. | A depth/leaf pre-pruned standalone CART gives an inspectable baseline in original feature units. | **Implement small validation-only CART** |
| K-means and hierarchical clustering | No clustering. | No borrower-segmentation question or downstream action is defined; annual macro features would mostly segment vintages. | Avoids clusters with no validated connection to default prediction or the macro-lift hypothesis. | **Skip** |
| SVM margins, soft margins, kernels, hinge loss | No SVM. Logistic and tree models already provide linear/nonlinear supervised baselines. | A full kernel SVM is impractical at this scale; a linear SVM would not yield native probabilities and would duplicate the linear comparison. | Avoids expensive tuning and extra calibration solely for syllabus coverage. | **Skip** |

## Changes implemented and why

1. Corrected `create_modeling_splits.py` to reproduce the actual 2007-2014 / 2015-2016 / 2017 design and corrected the stale sampling report.
2. Added classification log loss to the training metric function and refreshed `model_metrics.csv` and `final_test_results.csv` from saved predictions without refitting.
3. Exported saved model configurations and logistic coefficients. Odds-ratio columns are per transformed unit; coefficients are conditional, non-causal associations and class weighting means raw probabilities are not automatically calibrated.
4. Added `methodology_extensions.py`, which never reads `test.csv`. On matching rows and the same four-value `C` grid, lagged macro logistic regression achieved validation ROC-AUC 0.722924 versus 0.720925 and PR-AUC 0.411625 versus 0.411186, but worsened Brier 0.223795 versus 0.211410 and log loss 0.637126 versus 0.609928. This is a sensitivity result, not evidence to replace the borrower model.
5. Added a six-configuration, pre-pruned CART experiment using original numeric units. The selected depth-5/min-leaf-500 tree has validation ROC-AUC 0.704204 and PR-AUC 0.377603, below the matching logistic baseline; it is retained only for global rule readability.
6. Added 300-replicate paired, outcome-stratified bootstrap intervals for contemporaneous macro-minus-borrower changes on the already-inspected 2017 cohort. Logistic PR-AUC and Random Forest PR-AUC intervals include zero; XGBoost macro lift is negative for both ROC-AUC and PR-AUC. Even where an interval excludes zero, effect sizes remain practically tiny.
7. Corrected claims of “consistent positive lift,” separated the metric leaders, and qualified the single-year macro interpretation, test reuse, probability calibration, and resolved-status target.

## Why same-year annual macro values are not prediction-time-safe

The raw merge assigns each loan the completed annual value bearing the same year. Those quantities summarize an accounting period that is not complete for loans originated earlier in that year. World Bank metadata describes GDP growth as the change in an annual series and notes that most social/economic data are collected and reported annually or less often. WDI values can also be revised. Therefore, the saved contemporaneous experiment is useful as retrospective association but is not a real-time deployment design. The implemented prior-year sensitivity is safer but still uses final revised historical values rather than true point-in-time vintages.

References: [World Bank GDP-growth metadata](https://databank.worldbank.org/metadataglossary/world-development-indicators/series/NY.GDP.MKTP.KD.ZG), [World Bank data-frequency note](https://datahelpdesk.worldbank.org/knowledgebase/articles/77928-do-you-have-quarterly-monthly-or-higher-frequency), [WDI reporting-period guidance](https://datahelpdesk.worldbank.org/knowledgebase/articles/201203-are-all-wdi-series-on-a-calendar-year-reporting-pe).

## Verification performed

- All six primary models were retrained on 2026-10-12. Their validation selections, locked thresholds, and complete rounded metric table exactly match the archived pre-retrain run; fitted-model probabilities reproduce the newly saved prediction files to numerical precision.
- All six Python source files compile with `py_compile`.
- Saved split row counts, year sets, class counts, and target/status mapping were checked against the CSVs and training assertions.
- The validation-only extensions completed on 174,961 training and 259,361 validation rows; the extension module contains no test path or test read.
- Existing test metrics were recomputed from saved probabilities for log loss only; models and thresholds were not reselected.
- CART rules were exported with thresholds in original units rather than standardized units.
- The six saved estimators and two preprocessors load successfully; their selected configurations were exported.

## Remaining limitations

- The five national annual macro indicators provide only 11 year-level observations and no within-year geographic variation. Loan count does not create independent macro observations.
- The training period contains only 2,532 sampled loans from 2007-2009, while the already-inspected 2017 cohort is an expansion year. The study does not demonstrate recession generalization.
- True point-in-time vintage macro data are unavailable in the supplied extract; even one-year-lagged final WDI values may contain later revisions.
- Only resolved statuses are modeled. Excluding Current/late loans creates selection and loan-maturity bias, especially for the 15,793 sampled 2017 loans with 60-month terms; the target is not “default observed for every originated loan.”
- Class weighting improves attention to defaults but distorts the raw probability scale. Calibration curves/Brier/log loss are descriptive until calibration is fitted using a strictly later validation window.
- Grade, sub-grade, interest rate, and FICO pairs are correlated; coefficient signs and odds ratios must not be read causally or in isolation.
- Thresholds maximize validation F1, which encodes one implicit error tradeoff. A deployment study should specify default/missed-default costs before selecting an operating point.
- The 500k sample preserves year/target proportions, but training on the full eligible dataset and using time-blocked sensitivity checks would better assess sampling and temporal stability.
- The bootstrap quantifies loan-level sampling uncertainty conditional on this cohort/model fit; it does not address year-level uncertainty, data revisions, or model-selection uncertainty.

No additional course algorithms beyond the small CART interpretability baseline were useful. In particular, SGD, Naive Bayes, KNN, ID3/C4.5, clustering, SVM, and linear/polynomial regression were intentionally not added.
