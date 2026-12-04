# Turbofan Engine Remaining Useful Life

Predicts how many operating cycles a turbofan engine has left before failure, from its sensor history, on all four NASA C-MAPSS subsets.

![Predicted vs true remaining life, FD001](reports/figures/FD001_pred_vs_true.png)

## Business question

How early and how reliably can we tell that an engine is close to failure, so maintenance can be scheduled before it happens?

## Data

[NASA C-MAPSS](https://www.kaggle.com/datasets/behrad3d/nasa-cmaps) on Kaggle: simulated run-to-failure data for turbofan engines, in four subsets with one or six operating conditions and one or two fault modes. NASA provides the test engines and their true remaining life. The data is public domain.

## Key findings

All numbers come from [`reports/findings.md`](reports/findings.md), which the pipeline writes after the run.

| Subset | Conditions / faults | Conditions found | CV RMSE (5-fold, by engine) | Test RMSE | Baseline RMSE | Alert precision / recall |
|---|---|---:|---:|---:|---:|---|
| FD001 | 1 / 1 | 1 | 12.6 ± 1.4 | 11.8 | 41.9 | 100% / 88% |
| FD002 | 6 / 1 | 6 | 14.3 ± 0.9 | 13.1 | 44.9 | 95% / 98% |
| FD003 | 1 / 2 | 1 | 12.6 ± 2.9 | 11.7 | 43.7 | 95% / 95% |
| FD004 | 6 / 2 | 6 | 13.4 ± 1.6 | 13.7 | 45.6 | 98% / 89% |

1. Gradient boosting was chosen by cross-validation on every subset, over random forest and ridge regression. It cuts the error by 70% to 73% compared with predicting the mean.
2. The test error is in line with the cross-validation estimate on all four subsets, so the validation did not leak.
3. An alert when predicted life is 30 cycles or less flags engines close to failure with 95% to 100% precision and 88% to 98% recall.
4. The pipeline finds the six operating conditions in FD002 and FD004 on its own, without being told.

![Sensor trajectories, FD004](reports/figures/FD004_trajectories.png)

## How it was built

1. **Labels.** Remaining life is the last cycle minus the current cycle for training engines, capped at 125 cycles because early wear cannot be seen in the sensors. Test labels come from NASA's files.
2. **Operating conditions.** k-means on the three operating settings, with k chosen by silhouette score. Sensors are then normalised within each condition, which removes the condition effect and shows the wear trend:

   ![Sensor drift after normalisation, FD002](reports/figures/FD002_sensor_drift.png)
3. **Sensor selection.** Flat sensors and sensors unrelated to remaining life are dropped automatically.
4. **Features.** Trailing mean, standard deviation and slope over 5, 15 and 30 cycles per engine, plus engine age. A test checks that features at cycle *t* do not change when later cycles are removed.
5. **Validation.** GroupKFold by engine, with every preprocessing step refitted inside each fold. Validation engines are cut at random points to look like the test set. The test set is used once, after the model is chosen.
6. **Metrics.** RMSE, MAE, bias, the PHM08 score (which penalises late predictions more), the share of late predictions, and alert precision and recall.

File patterns, column names, the life cap, feature windows, model settings and the alert threshold are in `config/settings.json`.

## How to run

```bash
pip install -r requirements.txt
python run_pipeline.py --download          # download from Kaggle and run all four subsets (about 12 minutes on 4 cores)
python run_pipeline.py --subsets FD001     # one subset, about 1 minute
python -m pytest                           # 11 tests on real engines from data/sample
python notebooks/build_notebook.py         # re-run the notebook
```

Kaggle credentials go in `~/.kaggle/kaggle.json` or the `KAGGLE_USERNAME` and `KAGGLE_KEY` environment variables.

Other run-to-failure data works too: set `source.file_patterns`, `columns` (or `header: true` for CSV files with headers) and `subsets` in the config. A test renames every column and switches to CSV files using the config alone.

## Repository layout

```
config/      settings.json
src/         config, data (loading and labels), features, model (training and evaluation), report
notebooks/   walkthrough notebook
reports/     findings.md, tables, figures
data/        raw download and the test sample
tests/       pytest tests
```

## Licence

Code: MIT. Data: NASA C-MAPSS (public domain, via Kaggle).
