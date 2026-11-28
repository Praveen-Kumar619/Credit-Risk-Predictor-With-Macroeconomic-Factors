# Validation-only methodology extensions

This experiment never loads the 2017 test file. Model and threshold choices are based only on the 2007-2014 training set and 2015-2016 validation set.

## Lagged macro logistic comparison

| Feature_Set                |   Train_Rows |   Validation_Rows |   Best_C |   Validation_ROC_AUC |   Validation_PR_AUC |   Validation_Brier |   Validation_Log_Loss |   Delta_ROC_AUC_vs_Borrower |   Delta_PR_AUC_vs_Borrower |   Delta_Brier_vs_Borrower |   Delta_Log_Loss_vs_Borrower |
|:---------------------------|-------------:|------------------:|---------:|---------------------:|--------------------:|-------------------:|----------------------:|----------------------------:|---------------------------:|--------------------------:|-----------------------------:|
| Borrower_Only              |       174961 |            259361 |     0.01 |             0.720925 |            0.411186 |           0.21141  |              0.609928 |                    0        |                   0        |                  0        |                     0        |
| Borrower_Plus_Lagged_Macro |       174961 |            259361 |     0.1  |             0.722924 |            0.411625 |           0.223795 |              0.637126 |                    0.001999 |                   0.000439 |                  0.012384 |                     0.027199 |

The supplied WDI extract begins in 2007, leaving 97 training rows from 2007 without prior-year values; those values are handled by the training-fitted median imputer.

## Small pre-pruned CART baseline

|   Max_Depth |   Min_Samples_Leaf |   Node_Count |   Validation_ROC_AUC |   Validation_PR_AUC |   Validation_Brier |   Validation_Log_Loss |
|------------:|-------------------:|-------------:|---------------------:|--------------------:|-------------------:|----------------------:|
|           5 |                500 |           63 |             0.704204 |            0.377603 |           0.203185 |              0.590765 |
|           5 |               1500 |           61 |             0.704173 |            0.377573 |           0.203457 |              0.59131  |
|           4 |                500 |           31 |             0.70283  |            0.369605 |           0.200351 |              0.584553 |
|           4 |               1500 |           31 |             0.70283  |            0.369605 |           0.200351 |              0.584553 |
|           3 |                500 |           15 |             0.701746 |            0.358198 |           0.201545 |              0.588031 |
|           3 |               1500 |           15 |             0.701746 |            0.358198 |           0.201545 |              0.588031 |

CART is included only as a compact global-rule baseline. Random Forest and XGBoost already cover tree ensembles; ID3 and C4.5 are not claimed as implemented.