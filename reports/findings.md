# Turbofan RUL: results (auto-generated)

_Data: Kaggle `behrad3d/nasa-cmaps` (NASA C-MAPSS). Target: remaining useful life (cycles), capped at 125. Test metrics are computed **once**, on the last observed cycle of every official test engine, against NASA's true RUL file._

## Test-set performance

| subset | operating conditions found | sensors kept | model (chosen by CV) | CV RMSE | **test RMSE** | test MAE | PHM08 score | baseline RMSE | late predictions | alert precision | alert recall |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FD001 | 1 | 15 | hist gradient boosting | 12.6 ± 1.4 | **11.8** | 8.5 | 209 | 41.9 | 56% | 100% | 88% |
| FD002 | 6 | 16 | hist gradient boosting | 14.3 ± 0.9 | **13.1** | 9.5 | 789 | 44.9 | 44% | 95% | 98% |
| FD003 | 1 | 14 | hist gradient boosting | 12.6 ± 2.9 | **11.7** | 8.0 | 254 | 43.7 | 55% | 95% | 95% |
| FD004 | 6 | 14 | hist gradient boosting | 13.4 ± 1.6 | **13.7** | 9.2 | 904 | 45.6 | 51% | 98% | 89% |

Alert = predicted RUL ≤ 30 cycles, evaluated against true RUL ≤ 30.

## What the results show

- **FD001**: hist gradient boosting cuts RMSE by 72% vs predicting the mean. The test RMSE is within the CV estimate (12.6), so validation was honest. 1 operating condition(s) detected automatically. Dropped as flat: s1, s5, s10, s16, s18, s19; as uninformative: none. Top feature: `age_cycles`. The maintenance alert catches 88% of engines within 30 cycles of failure (3 missed) with 100% precision.
- **FD002**: hist gradient boosting cuts RMSE by 71% vs predicting the mean. The test RMSE is within the CV estimate (14.3), so validation was honest. 6 operating condition(s) detected automatically (silhouette 1.00); sensors were normalised per condition. Dropped as flat: s1, s5, s18, s19; as uninformative: s10. Top feature: `age_cycles`. The maintenance alert catches 98% of engines within 30 cycles of failure (1 missed) with 95% precision.
- **FD003**: hist gradient boosting cuts RMSE by 73% vs predicting the mean. The test RMSE is within the CV estimate (12.6), so validation was honest. 1 operating condition(s) detected automatically. Dropped as flat: s1, s5, s16, s18, s19; as uninformative: s15, s21. Top feature: `s12_slope30`. The maintenance alert catches 95% of engines within 30 cycles of failure (1 missed) with 95% precision.
- **FD004**: hist gradient boosting cuts RMSE by 70% vs predicting the mean. The test RMSE is within the CV estimate (13.4), so validation was honest. 6 operating condition(s) detected automatically (silhouette 1.00); sensors were normalised per condition. Dropped as flat: s1, s5, s18, s19; as uninformative: s15, s20, s21. Top feature: `s11_mean5`. The maintenance alert catches 89% of engines within 30 cycles of failure (6 missed) with 98% precision.

## Validation design

- **GroupKFold by engine**: no engine appears in both a training and a validation fold. The number of shared engines is reported as 0 in `reports/tables/*_cv_summary.csv`.
- Feature scaling, condition clustering and sensor selection are re-fitted **inside each fold**, so there is no preprocessing leakage.
- Validation engines are evaluated at random truncation points, which mimics the test set (engines cut before failure).
- Rolling features use trailing windows only, so no future cycles are used.
- The test set is touched once, after model selection.
