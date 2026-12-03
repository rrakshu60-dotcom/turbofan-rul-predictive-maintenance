"""Model selection with unit-grouped CV on train, then a single honest evaluation on the official test set."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FeatureBuilder

META = {"subset", "rul", "rul_capped", "condition"}


def phm_score(y_true, y_pred) -> float:
    """PHM08 asymmetric score: late predictions (over-estimating RUL) are penalised more than early ones."""
    d = np.asarray(y_pred, float) - np.asarray(y_true, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def metrics(y_true, y_pred, alert: int) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    e = y_pred - y_true
    at, ap = y_true <= alert, y_pred <= alert
    tp, fp, fn = int((at & ap).sum()), int((~at & ap).sum()), int((at & ~ap).sum())
    return {"rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e))), "bias": float(e.mean()),
            "phm_score": phm_score(y_true, y_pred), "late_share": float((e > 0).mean()),
            "alert_precision": tp / (tp + fp) if tp + fp else np.nan, "alert_recall": tp / (tp + fn) if tp + fn else np.nan,
            "alert_tp": tp, "alert_fp": fp, "alert_fn": fn, "n": len(y_true)}


def make_models(cfg) -> dict:
    m, seed = cfg.s["models"], cfg.s["validation"]["random_seed"]
    return {
        "ridge": make_pipeline(StandardScaler(), Ridge(**m["ridge"])),
        "random_forest": RandomForestRegressor(random_state=seed, **m["random_forest"]),
        "hist_gradient_boosting": HistGradientBoostingRegressor(random_state=seed, **m["hist_gradient_boosting"]),
    }


def feature_cols(F: pd.DataFrame, cfg) -> list[str]:
    return [c for c in F.columns if c not in META | {cfg.id, cfg.time}]


def truncation_rows(F: pd.DataFrame, cfg, k: int, seed: int) -> pd.DataFrame:
    """Mimic the test set inside CV: for each held-out unit pick k random cut points (rows) to evaluate."""
    rng = np.random.default_rng(seed)
    idx = []
    for _, g in F.groupby(cfg.id):
        idx.extend(rng.choice(g.index, size=min(k, len(g)), replace=False))
    return F.loc[idx]


def cross_validate(train: pd.DataFrame, cfg) -> tuple[pd.DataFrame, pd.DataFrame]:
    v, alert = cfg.s["validation"], cfg.s["maintenance"]["alert_threshold_cycles"]
    gkf = GroupKFold(n_splits=v["cv_folds"])
    rows, leak = [], []
    units = train[cfg.id].values
    for fold, (tr_i, va_i) in enumerate(gkf.split(train, groups=units)):
        tr, va = train.iloc[tr_i], train.iloc[va_i]
        leak.append(len(set(tr[cfg.id]) & set(va[cfg.id])))
        fb = FeatureBuilder(cfg).fit(tr)                       # features fitted inside the fold (no leakage)
        Ftr, Fva = fb.transform(tr), fb.transform(va)
        Fva_t = truncation_rows(Fva, cfg, v["truncations_per_unit"], v["random_seed"] + fold)
        cols = feature_cols(Ftr, cfg)
        rows.append({"model": "baseline_mean", "fold": fold, **metrics(Fva_t.rul_capped, np.full(len(Fva_t), Ftr.rul_capped.mean()), alert)})
        for name, m in make_models(cfg).items():
            m.fit(Ftr[cols], Ftr.rul_capped)
            p = np.clip(m.predict(Fva_t[cols]), 0, None)
            rows.append({"model": name, "fold": fold, **metrics(Fva_t.rul_capped, p, alert)})
    res = pd.DataFrame(rows)
    summary = res.groupby("model")[["rmse", "mae", "phm_score", "late_share"]].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary["units_shared_between_folds"] = sum(leak)
    return res, summary.sort_values("rmse_mean")


def fit_and_test(train: pd.DataFrame, test: pd.DataFrame, cfg, model_name: str) -> dict:
    """Fit features + chosen model on all training units; evaluate ONCE on the last cycle of each test unit."""
    alert = cfg.s["maintenance"]["alert_threshold_cycles"]
    fb = FeatureBuilder(cfg).fit(train)
    Ftr, Fte = fb.transform(train), fb.transform(test)
    cols = feature_cols(Ftr, cfg)
    last = Fte.loc[Fte.groupby(cfg.id)[cfg.time].idxmax()]
    out = {"features": fb.summary, "n_features": len(cols)}
    preds = {}
    base = np.full(len(last), Ftr.rul_capped.mean())
    out["test_baseline"] = metrics(last.rul_capped, base, alert)
    models = make_models(cfg)
    for name, m in models.items():
        m.fit(Ftr[cols], Ftr.rul_capped)
        preds[name] = np.clip(m.predict(last[cols]), 0, None)
    out["test_all_models"] = {n: metrics(last.rul_capped, p, alert) for n, p in preds.items()}
    out["test"] = out["test_all_models"][model_name]
    # vs uncapped truth too (what the business actually experiences)
    out["test_vs_uncapped"] = metrics(last.rul, preds[model_name], alert)
    m = models[model_name]
    imp = permutation_importance(m, last[cols], last.rul_capped, n_repeats=10, random_state=cfg.s["validation"]["random_seed"],
                                 scoring="neg_root_mean_squared_error")
    out["importance"] = pd.DataFrame({"feature": cols, "importance": imp.importances_mean, "std": imp.importances_std}) \
        .sort_values("importance", ascending=False)
    out["predictions"] = last[[cfg.id, cfg.time, "rul", "rul_capped"]].assign(predicted=preds[model_name]).reset_index(drop=True)
    # full-trajectory predictions for a few units (for plotting the degradation tracking)
    out["trajectories"] = Fte[[cfg.id, cfg.time, "rul", "rul_capped"]].assign(predicted=np.clip(m.predict(Fte[cols]), 0, None))
    return out
