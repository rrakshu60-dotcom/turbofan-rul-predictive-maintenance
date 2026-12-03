"""Generates + executes notebooks/turbofan_rul.ipynb. Uses src/ modules and the outputs of run_pipeline.py."""
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

HERE = Path(__file__).resolve().parent
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# Predictive maintenance: remaining useful life of turbofan engines (NASA C-MAPSS)\n"
       "Walkthrough of the pipeline in `src/`. File layout, column names, label cap, feature windows, models and the maintenance alert threshold come from `config/settings.json`."),
    code("import sys, json; sys.path.insert(0, '..')\nimport pandas as pd\nfrom IPython.display import Image, Markdown\n"
         "from src import config, data, features\ncfg = config.load()"),
    md("## 1. Data and labels\nTraining engines run to failure, so RUL = last cycle − current cycle. Test engines stop early, and NASA provides the true RUL at their last cycle."),
    code("tr, te = data.load_subset(cfg, 'FD001')\ndata.validate(tr, te, cfg)"),
    code("tr.head()"),
    md("## 2. Feature engineering (fitted on train only)\nOperating-condition detection, per-condition normalisation, automatic sensor selection and causal rolling statistics."),
    code("for s in cfg.s['subsets']:\n    t, _ = data.load_subset(cfg, s)\n    fb = features.FeatureBuilder(cfg).fit(t)\n    print(s, fb.summary)"),
    code("Image('../reports/figures/FD001_sensor_drift.png')"),
    md("## 3. Model selection: GroupKFold by engine"),
    code("for s in cfg.s['subsets']:\n    display(pd.read_csv(f'../reports/tables/{s}_cv_summary.csv', index_col=0).round(2).style.set_caption(s))"),
    md("## 4. Official test set (evaluated once)"),
    code("for s in cfg.s['subsets']:\n    display(pd.read_csv(f'../reports/tables/{s}_test_metrics.csv', index_col=0).round(3).style.set_caption(s))"),
    code("Image('../reports/figures/FD001_pred_vs_true.png')"), code("Image('../reports/figures/FD001_trajectories.png')"),
    code("Image('../reports/figures/FD004_pred_vs_true.png')"), code("Image('../reports/figures/FD001_importance.png')"),
    md("## 5. Generated findings"), code("Markdown(open('../reports/findings.md').read())"),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(HERE)}})
nbf.write(nb, HERE / "turbofan_rul.ipynb"); print("notebook written")
