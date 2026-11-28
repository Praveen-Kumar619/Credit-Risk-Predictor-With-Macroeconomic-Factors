# Extension results

These are post-hoc analyses of the existing 2007–2017 project. The 2017 cohort is the **previously examined test**, not a fresh holdout. All new threshold, calibration, and interaction choices were made from validation predictions only. No existing scripts, results, predictions, or model files were modified.

## 1. Expanding-window evaluation

- Six test years (2012–2017) were evaluated with train years `< T-1`, validation year `T-1`, and test year `T`; training/validation/test caps were stratified by year and outcome to keep runtime bounded.
- Macro features produced positive B-minus-A changes in the requested ranking metrics on 10 of 12 model/metric fold combinations: LR 10, RF 7, XGB 6 positive fold-metric results.
- Improvements were generally small and unstable; a change around 0.001 ROC-AUC is negligible, not evidence of robust macro lift.

## 2. Origination-year proxy

- Year dummies (C) did not consistently beat macro features (B). For LR, B ROC-AUC was 0.7054 versus C 0.7053; for RF, B was 0.6986 versus C 0.6984; for XGB, B was 0.7013 versus C 0.7010.
- LR macro AP was 0.3961 versus 0.3960 for year dummies; the differences are negligible.
- Year dummies are therefore a useful temporal proxy/sensitivity check, not a replacement for the macro specification or evidence of causal macro effects.

## 3. Recalibration

- Validation-fitted Platt and isotonic calibration were applied to 2017 predictions for all six main models.
- Calibration materially reduced LR-A Brier from 0.2189 to 0.1619 and ECE10 from 0.2333 to 0.0184 (Platt); LR-B Brier moved from 0.1727 to 0.1656 and ECE10 from 0.0997 to 0.0563.
- Calibration improves probability interpretation; it does not change ranking metrics and does not make the 2017 cohort a new holdout.

## 4. Cost-sensitive thresholds

- Validation-selected thresholds were evaluated for FN:FP ratios 1, 2, 3, 5, 8, and 10, alongside each model's existing validation-F1 threshold.
- Higher FN costs lowered thresholds, increased approval rates and recall, and reduced precision; for example LR-A recall rose from 0.129 at ratio 1 to 0.953 at ratio 10.
- There is no universally best threshold: the ratio must reflect the business cost of missed defaults versus false positives. Costs are reported per 2017 loan for the previously examined test.

## 5. Logistic interactions

- Macro-standardized interactions with grade, term, and interest rate gave LR-B-interaction ROC-AUC 0.7059 and AP 0.3967 versus LR-A 0.7052/0.3959 and LR-B 0.7053/0.3961.
- The 300-resample paired bootstrap AP difference was +0.00072 versus A (95% interval +0.00022 to +0.00120), while B-minus-A was +0.00015 (−0.00018 to +0.00046).
- This is a small ranking change, larger than the earlier near-constant-offset case but still not evidence of causality or dependable generalization.

## 6. Explainability

- TreeSHAP global bar and beeswarm plots were generated for XGB-A and XGB-B using a 20,000-loan stratified sample of 2017; mean absolute SHAP tables were also exported.
- The largest SHAP contributions were borrower variables such as interest rate, purpose, employment-length missingness, income, and term. Macro variables should be read as annual association, not causal effect.
- LR-B permutation importance was computed on a bounded stratified sample; it is a predictive sensitivity diagnostic, not a causal ranking.

## What this changes in the report's conclusions

The main conclusion remains: annual macro indicators add at most small, model-dependent predictive information beyond borrower features for within-2017 ranking. Rolling-origin results make the temporal claim more nuanced because macro changes are sometimes positive across folds, but not consistently large. Year dummies do not explain away the result. Recalibration and cost-sensitive thresholds are useful deployment extensions, while interactions are a modest sensitivity analysis rather than a reason to claim macroeconomic causality. The 2017 results remain post-hoc evidence from a previously examined test cohort.
