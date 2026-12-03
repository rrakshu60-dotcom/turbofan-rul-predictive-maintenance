"""Runs every configured subset, writes tables, figures and an auto-generated findings report."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import data, model  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, TEXT, MUTED, GRID, GREY = "#257de0", "#f47230", "#00b894", "#f2a600", "#191919", "#666666", "#e7e7e7", "#b4b4b4"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRID,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": MUTED, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "axes.titlesize": 11, "axes.titlecolor": TEXT})


def run_subset(cfg, subset: str, quiet=False) -> dict:
    say = (lambda *a: None) if quiet else print
    tr, te = data.load_subset(cfg, subset)
    checks = data.validate(tr, te, cfg)
    say(f"[{subset}] cross-validating …")
    folds, summ = model.cross_validate(tr, cfg)
    best = summ.drop("baseline_mean", errors="ignore").index[0]
    say(f"[{subset}] best by CV RMSE: {best}; testing …")
    out = model.fit_and_test(tr, te, cfg, best)
    return {"subset": subset, "train": tr, "checks": checks, "cv_folds": folds, "cv_summary": summ, "best_model": best, **out}


def save_tables(r: dict, cfg) -> None:
    t = cfg.reports / "tables"; t.mkdir(parents=True, exist_ok=True); s = r["subset"]
    r["checks"].to_csv(t / f"{s}_data_checks.csv", index=False)
    r["cv_folds"].to_csv(t / f"{s}_cv_folds.csv", index=False)
    r["cv_summary"].to_csv(t / f"{s}_cv_summary.csv")
    r["importance"].to_csv(t / f"{s}_importance.csv", index=False)
    r["predictions"].to_csv(t / f"{s}_test_predictions.csv", index=False)
    pd.DataFrame(r["test_all_models"]).T.assign(baseline=False).pipe(
        lambda d: pd.concat([d, pd.DataFrame([r["test_baseline"]], index=["baseline_mean"]).assign(baseline=True)])
    ).to_csv(t / f"{s}_test_metrics.csv")


def figures(r: dict, cfg) -> list[str]:
    out = cfg.reports / "figures"; out.mkdir(parents=True, exist_ok=True); s = r["subset"]; paths = []
    p = r["predictions"]; cap = cfg.s["labels"]["rul_cap"]; alert = cfg.s["maintenance"]["alert_threshold_cycles"]
    # predicted vs true (sorted by true RUL)
    q = p.sort_values("rul_capped").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.plot(q.index, q.rul_capped, color=TEXT, lw=1.5, label=f"true RUL (capped at {cap})")
    ax.scatter(q.index, q.predicted, s=14, color=BLUE, label="predicted", zorder=3)
    ax.axhline(alert, color=ORANGE, lw=1, ls="--"); ax.text(0, alert + 2, f"maintenance alert ≤ {alert} cycles", color=ORANGE, fontsize=8)
    ax.set_xlabel("test engines, sorted by true RUL"); ax.set_ylabel("cycles"); ax.set_ylim(0, None); ax.grid(axis="y", color=GRID)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title(f"{s}: predicted vs true RUL at the last observed cycle — RMSE {r['test']['rmse']:.1f} ({r['best_model'].replace('_', ' ')})")
    fig.tight_layout(); f = out / f"{s}_pred_vs_true.png"; fig.savefig(f, dpi=150); plt.close(fig); paths.append(str(f))
    paths.append(error_figure(p, s, cfg))
    # trajectories for 4 test units with the longest histories
    tj = r["trajectories"]; uid, tc = cfg.id, cfg.time
    units = tj.groupby(uid)[tc].max().sort_values().index[-4:]
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.8), sharey=True)
    for ax, u in zip(axes, units):
        g = tj[tj[uid] == u]
        ax.plot(g[tc], g.rul_capped, color=TEXT, lw=1.2); ax.plot(g[tc], g.predicted, color=BLUE, lw=1.4)
        ax.set_title(f"engine {u}", fontsize=9); ax.grid(color=GRID); ax.set_xlabel("cycle")
    axes[0].set_ylabel("RUL"); axes[0].legend(["true (capped)", "predicted"], frameon=False, fontsize=7)
    fig.suptitle(f"{s}: RUL tracked over each engine's observed life", x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout(); f = out / f"{s}_trajectories.png"; fig.savefig(f, dpi=150); plt.close(fig); paths.append(str(f))
    # importance
    imp = r["importance"].head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.barh(imp.feature, imp.importance, xerr=imp["std"], color=[BLUE if i == len(imp) - 1 else GREY for i in range(len(imp))], error_kw={"ecolor": MUTED})
    ax.set_xlabel("increase in test RMSE when shuffled"); ax.grid(axis="x", color=GRID)
    ax.set_title(f"{s}: most informative features (permutation importance)")
    fig.tight_layout(); f = out / f"{s}_importance.png"; fig.savefig(f, dpi=150); plt.close(fig); paths.append(str(f))
    return paths


def error_figure(p, s, cfg) -> str:
    out = cfg.reports / "figures"; alert = cfg.s["maintenance"]["alert_threshold_cycles"]
    fig, ax = plt.subplots(figsize=(8, 3.0))
    e = p.predicted - p.rul_capped
    ax.scatter(p.rul_capped, e, s=14, color=np.where(e > 0, ORANGE, BLUE))
    ax.axhline(0, color=TEXT, lw=.8); ax.grid(color=GRID)
    ax.set_xlabel("true RUL (capped)"); ax.set_ylabel("prediction error (cycles)")
    near = (e[p.rul_capped <= alert]).abs().mean(); far = (e[p.rul_capped > alert]).abs().mean()
    trend = (f"errors shrink near failure (MAE {near:.1f} within {alert} cycles vs {far:.1f} further out)" if near < far
             else f"errors do not shrink near failure (MAE {near:.1f} vs {far:.1f})")
    ax.set_title(f"{s}: {trend}; orange = late (costly)")
    fig.tight_layout(); f = out / f"{s}_error_vs_true.png"; fig.savefig(f, dpi=150); plt.close(fig)
    return str(f)


def sensor_figure(r: dict, cfg) -> str:
    """Raw degradation signal for the selected sensors over normalised life (train, run-to-failure)."""
    from .features import FeatureBuilder
    raw = r["train"]; uid, tc = cfg.id, cfg.time
    fb = FeatureBuilder(cfg).fit(raw)
    tr = raw.assign(condition=fb.km.predict(fb.set_scaler.transform(raw[cfg.s["columns"]["settings"]].values)))
    tr = fb._normalise(tr, fb.sensors)                       # per-condition z-scores, so regime switches don't hide drift
    tr["life_frac"] = tr[tc] / tr.groupby(uid)[tc].transform("max")
    sensors = fb.sensors[:6]
    fig, axes = plt.subplots(2, 3, figsize=(11, 5))
    for ax, s in zip(axes.flat, sensors):
        b = tr.groupby(pd.cut(tr.life_frac, 20, labels=False))[s]
        ax.fill_between(np.arange(20) / 19, b.quantile(.1), b.quantile(.9), color=BLUE, alpha=.15, lw=0)
        ax.plot(np.arange(20) / 19, b.median(), color=BLUE, lw=2)
        ax.set_title(f"{s} (z-score within operating condition)", fontsize=9); ax.grid(color=GRID); ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
    for ax in axes[-1]:
        ax.set_xlabel("share of engine life elapsed")
    fig.suptitle(f"{r['subset']}: sensor drift towards failure (median and 10–90% band across training engines)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(); f = cfg.reports / "figures" / f"{r['subset']}_sensor_drift.png"; fig.savefig(f, dpi=150); plt.close(fig)
    return str(f)


def findings_md(results: list[dict], cfg) -> str:
    alert, cap = cfg.s["maintenance"]["alert_threshold_cycles"], cfg.s["labels"]["rul_cap"]
    L = ["# Turbofan RUL: results (auto-generated)", "",
         f"_Data: Kaggle `{cfg.s['source']['kaggle_dataset']}` (NASA C-MAPSS). Target: remaining useful life (cycles), capped at {cap}. "
         f"Test metrics are computed **once**, on the last observed cycle of every official test engine, against NASA's true RUL file._", "",
         "## Test-set performance", "",
         "| subset | operating conditions found | sensors kept | model (chosen by CV) | CV RMSE | **test RMSE** | test MAE | PHM08 score | baseline RMSE | late predictions | alert precision | alert recall |",
         "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        t, cv = r["test"], r["cv_summary"].loc[r["best_model"]]
        L.append(f"| {r['subset']} | {r['features']['n_conditions']} | {len(r['features']['sensors_used'])} | {r['best_model'].replace('_', ' ')} | "
                 f"{cv.rmse_mean:.1f} ± {cv.rmse_std:.1f} | **{t['rmse']:.1f}** | {t['mae']:.1f} | {t['phm_score']:,.0f} | {r['test_baseline']['rmse']:.1f} | "
                 f"{t['late_share']:.0%} | {t['alert_precision']:.0%} | {t['alert_recall']:.0%} |")
    L += ["", f"Alert = predicted RUL ≤ {alert} cycles, evaluated against true RUL ≤ {alert}.", ""]
    L += ["## What the results show", ""]
    for r in results:
        t, fs = r["test"], r["features"]
        gain = 1 - t["rmse"] / r["test_baseline"]["rmse"]
        cv_rmse = r["cv_summary"].loc[r["best_model"], "rmse_mean"]
        gap = t["rmse"] - cv_rmse
        L.append(f"- **{r['subset']}**: {r['best_model'].replace('_', ' ')} cuts RMSE by {gain:.0%} vs predicting the mean. "
                 f"The test RMSE is {'within' if abs(gap) <= 2 * r['cv_summary'].loc[r['best_model'], 'rmse_std'] + 1 else 'outside'} the CV estimate "
                 f"({cv_rmse:.1f}), so validation was {'honest' if abs(gap) <= 2 * r['cv_summary'].loc[r['best_model'], 'rmse_std'] + 1 else 'optimistic — see notes'}. "
                 f"{fs['n_conditions']} operating condition(s) detected automatically"
                 + (f" (silhouette {fs['best_silhouette']:.2f}); sensors were normalised per condition." if fs["n_conditions"] > 1 else ".")
                 + f" Dropped as flat: {', '.join(fs['dropped_flat']) or 'none'}; as uninformative: {', '.join(fs['dropped_uninformative']) or 'none'}. "
                 f"Top feature: `{r['importance'].feature.iloc[0]}`. The maintenance alert catches {t['alert_recall']:.0%} of engines within {alert} cycles of failure "
                 f"({t['alert_fn']} missed) with {t['alert_precision']:.0%} precision.")
    L += ["", "## Validation design", "",
          "- **GroupKFold by engine**: no engine appears in both a training and a validation fold. The number of shared engines is reported as 0 in `reports/tables/*_cv_summary.csv`.",
          "- Feature scaling, condition clustering and sensor selection are re-fitted **inside each fold**, so there is no preprocessing leakage.",
          "- Validation engines are evaluated at random truncation points, which mimics the test set (engines cut before failure).",
          "- Rolling features use trailing windows only, so no future cycles are used.",
          "- The test set is touched once, after model selection.", ""]
    return "\n".join(L)


def run_all(cfg, subsets=None, quiet=False) -> list[dict]:
    results = []
    for s in subsets or cfg.s["subsets"]:
        r = run_subset(cfg, s, quiet)
        save_tables(r, cfg); figures(r, cfg); sensor_figure(r, cfg)
        results.append(r)
    (cfg.reports / "findings.md").write_text(findings_md(results, cfg))
    summary = {r["subset"]: {"best_model": r["best_model"], "test": r["test"], "baseline": r["test_baseline"], "features": r["features"]} for r in results}
    (cfg.reports / "tables" / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return results
