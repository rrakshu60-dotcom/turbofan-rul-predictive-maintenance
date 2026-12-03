"""Tests on a real subset of NASA C-MAPSS (first 25 engines of FD001/FD002, data/sample)."""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config, data, features, model

ROOT = Path(__file__).resolve().parents[1]


def make_cfg(tmp, edit=None):
    shutil.copytree(ROOT / "config", tmp / "config")
    s = json.loads((tmp / "config/settings.json").read_text())
    s["source"]["raw_dir"] = str(ROOT / "data/sample")
    s["validation"].update(cv_folds=3, truncations_per_unit=3)
    s["models"]["random_forest"]["n_estimators"] = 40
    s["models"]["hist_gradient_boosting"]["max_iter"] = 60
    if edit:
        edit(s)
    (tmp / "config/settings.json").write_text(json.dumps(s))
    return config.load(tmp / "config", tmp)


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    return make_cfg(tmp_path_factory.mktemp("c"))


def test_train_labels(cfg):
    tr, te = data.load_subset(cfg, "FD001")
    last = tr.groupby("unit").tail(1)
    assert (last.rul == 0).all()
    u1 = tr[tr.unit == 1]
    assert (u1.rul.values == np.arange(len(u1))[::-1]).all()
    assert tr.rul_capped.max() == cfg.s["labels"]["rul_cap"]


def test_test_labels_use_nasa_truth(cfg):
    tr, te = data.load_subset(cfg, "FD001")
    truth = pd.read_csv(ROOT / "data/sample/RUL_FD001.txt", header=None)[0].values
    last = te.loc[te.groupby("unit").cycle.idxmax()].sort_values("unit")
    assert (last.rul.values == truth).all()


def test_data_checks_pass(cfg):
    tr, te = data.load_subset(cfg, "FD001")
    c = data.validate(tr, te, cfg).set_index("check").value
    assert c["non-consecutive cycles (train)"] == 0 and c["missing values"] == 0 and c["train: every unit ends at RUL 0"] == 0


def test_condition_detection(cfg):
    tr1, _ = data.load_subset(cfg, "FD001")
    tr2, _ = data.load_subset(cfg, "FD002")
    assert features.FeatureBuilder(cfg).fit(tr1).n_conditions == 1          # single condition (sea level)
    assert features.FeatureBuilder(cfg).fit(tr2).n_conditions == 6          # six flight conditions


def test_flat_sensors_dropped_automatically(cfg):
    tr, _ = data.load_subset(cfg, "FD001")
    fb = features.FeatureBuilder(cfg).fit(tr)
    assert {"s1", "s5", "s10", "s16", "s18", "s19"} <= set(fb.dropped["flat"]) | set(fb.dropped["uninformative"])


def test_rolling_features_are_causal(cfg):
    tr, _ = data.load_subset(cfg, "FD001")
    fb = features.FeatureBuilder(cfg).fit(tr)
    full = fb.transform(tr[tr.unit == 1])
    cut = fb.transform(tr[(tr.unit == 1) & (tr.cycle <= 50)])
    cols = [c for c in cut.columns if c not in ("rul", "rul_capped", "subset")]
    pd.testing.assert_frame_equal(full[full.cycle <= 50][cols].reset_index(drop=True), cut[cols].reset_index(drop=True))


def test_rolling_slope_exact():
    d = pd.DataFrame({"unit": [1] * 6, "y": [0, 2, 4, 6, 8, 10.0]})
    s = features._rolling_slope(d, "unit", "y", 3)
    assert s.iloc[0] == 0 and np.allclose(s.iloc[1:], 2.0)


def test_phm_score_asymmetric():
    assert model.phm_score([50], [60]) > model.phm_score([50], [40]) > 0
    assert model.phm_score([50], [50]) == 0


def test_cv_groups_by_engine_and_beats_baseline(cfg):
    tr, _ = data.load_subset(cfg, "FD001")
    folds, summ = model.cross_validate(tr, cfg)
    assert (summ.units_shared_between_folds == 0).all()
    best = summ.drop("baseline_mean").rmse_mean.min()
    assert best < summ.loc["baseline_mean", "rmse_mean"]


def test_header_and_column_names_from_config(tmp_path):
    src = ROOT / "data/sample"; d = tmp_path / "raw"; d.mkdir()
    order = json.loads((ROOT / "config/settings.json").read_text())["columns"]["order_when_no_header"]
    names = {c: f"col_{c}" for c in order}
    for k in ["train", "test"]:
        df = pd.read_csv(src / f"{k}_FD001.txt", sep=r"\s+", header=None)
        df.columns = [names[c] for c in order]
        df.to_csv(d / f"{k}_FD001.csv", index=False)
    shutil.copy(src / "RUL_FD001.txt", d / "RUL_FD001.txt")

    def edit(s):
        s["source"].update(raw_dir=str(d), header=True, separator=",",
                           file_patterns={"train": "train_{subset}.csv", "test": "test_{subset}.csv", "rul": "RUL_{subset}.txt"})
        c = s["columns"]
        c.update(id=names["unit"], time=names["cycle"], settings=[names[x] for x in c["settings"]], sensors=[names[x] for x in c["sensors"]])
    c2 = make_cfg(tmp_path / "c", edit)
    tr, te = data.load_subset(c2, "FD001")
    tr0, _ = data.load_subset(make_cfg(tmp_path / "d"), "FD001")
    assert (tr.rul.values == tr0.rul.values).all()


def test_rul_count_mismatch_raises(tmp_path):
    d = tmp_path / "raw"; shutil.copytree(ROOT / "data/sample", d)
    pd.read_csv(d / "RUL_FD001.txt", header=None).iloc[:-1].to_csv(d / "RUL_FD001.txt", header=False, index=False)
    c = make_cfg(tmp_path / "c", lambda s: s["source"].update(raw_dir=str(d)))
    with pytest.raises(data.SchemaError):
        data.load_subset(c, "FD001")
