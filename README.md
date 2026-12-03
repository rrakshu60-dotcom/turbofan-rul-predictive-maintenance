# Turbofan Engine Predictive Maintenance: Remaining Useful Life (NASA C-MAPSS)

This project predicts how many operating cycles a turbofan engine has left before failure (remaining useful life, RUL)
from its sensor history. It uses NASA's C-MAPSS run-to-failure simulation data, from the Kaggle dataset
[NASA C-MAPSS](https://www.kaggle.com/datasets/behrad3d/nasa-cmaps), and covers all four subsets: one or six operating
conditions, and one or two fault modes.

The model is chosen with **engine-grouped cross-validation**, then evaluated **once** on NASA's official test engines
against NASA's true-RUL files. Results are also translated into a maintenance decision: an alert when predicted RUL is
at or below 30 cycles. Nothing is tuned to a subset by hand. File patterns, column names, the RUL cap, feature windows,
model parameters and the alert threshold all live in `config/settings.json`.

![Predicted vs true](reports/figures/FD001_pred_vs_true.png)

## Results on the official test sets
_Generated in [`reports/findings.md`](reports/findings.md)._

| Subset | Conditions / faults | Conditions found automatically | CV RMSE (5-fold, by engine) | **Test RMSE** | Baseline RMSE | Alert precision / recall (≤ 30 cycles) |
|---|---|---:|---:|---:|---:|---|
| FD001 | 1 / 1 | 1 | 12.6 ± 1.4 | **11.8** | 41.9 | 100% / 88% |
| FD002 | 6 / 1 | 6 | 14.3 ± 0.9 | **13.1** | 44.9 | 95% / 98% |
| FD003 | 1 / 2 | 1 | 12.6 ± 2.9 | **11.7** | 43.7 | 95% / 95% |
| FD004 | 6 / 2 | 6 | 13.4 ± 1.6 | **13.7** | 45.6 | 98% / 89% |

- Gradient boosting was chosen by CV on every subset over random forest and ridge. It cuts RMSE by **70–73%** relative to predicting the mean.
- Test RMSE falls inside the CV estimate on all four subsets, so the validation design did not leak.
- These test RMSEs (11.7–13.7 cycles) fall in the range typically reported for feature-based models on this benchmark. PHM08 asymmetric scores are in the findings report.
- The maintenance alert flags engines within 30 cycles of failure with 95–100% precision and 88–98% recall.

![Trajectories](reports/figures/FD004_trajectories.png)

## Method
1. **Labels**: RUL = last cycle − current cycle for training engines. Test labels come from NASA's RUL file. The training target is capped at 125 cycles (piecewise-linear), a common convention because early-life degradation is not observable.
2. **Operating-condition detection**: k-means on the three settings, with k chosen by silhouette (k = 1 unless the clusters are clear). It finds **6** regimes in FD002/FD004 and **1** in FD001/FD003, without being told.
3. **Per-condition normalisation** of sensors removes the regime effect and exposes the degradation trend:

   ![Drift](reports/figures/FD002_sensor_drift.png)
4. **Automatic sensor selection**: drops flat sensors (for example s1, s5, s18, s19) and sensors with no relation to RUL.
5. **Causal rolling features** per engine (trailing mean, standard deviation and least-squares slope over 5/15/30 cycles), plus engine age. A test checks that features at cycle *t* do not change when later cycles are removed.
6. **Validation**: GroupKFold by engine, with every preprocessing step re-fitted inside each fold. Validation engines are scored at random truncation points to mimic the test set. The test set is used once.
7. **Metrics**: RMSE, MAE, bias, the PHM08 asymmetric score (late predictions cost more), share of late predictions, and alert precision/recall.

## Run it
```bash
pip install -r requirements.txt
python run_pipeline.py --download          # Kaggle token in KAGGLE_API_TOKEN / KAGGLE_USERNAME+KAGGLE_KEY / ~/.kaggle/kaggle.json
python run_pipeline.py --subsets FD001     # one subset (~1 min); all four ~12 min on 4 cores
python -m pytest                            # 11 tests on real engines (data/sample)
python notebooks/build_notebook.py          # re-executes notebooks/turbofan_rul.ipynb
```
Other run-to-failure data works too: set `source.file_patterns`, `columns` (or `header: true` for CSVs with headers)
and `subsets` in the config. A test renames every column and switches to CSV files using config alone.

## Skills demonstrated
Time-series feature engineering · predictive modelling (scikit-learn) · leakage-free validation · unsupervised
clustering · model evaluation tied to a business decision · Python · reproducible reporting · aerospace domain data.

Code: MIT. Data: NASA C-MAPSS (public domain, via Kaggle).
