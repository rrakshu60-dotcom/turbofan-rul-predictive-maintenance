"""Feature engineering fitted on TRAIN ONLY and applied to test:
  1. operating-condition detection (k-means on settings, k chosen by silhouette; k=1 if no clear clusters)
  2. per-condition standardisation of sensors (removes the regime effect in multi-condition subsets)
  3. automatic sensor selection (drop flat / uninformative sensors)
  4. causal rolling features per unit (mean, std, least-squares slope over trailing windows) — no future data."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


@dataclass
class FeatureBuilder:
    cfg: object
    n_conditions: int = 1
    km: KMeans | None = None
    set_scaler: StandardScaler | None = None
    stats: pd.DataFrame | None = None
    sensors: list = field(default_factory=list)
    dropped: dict = field(default_factory=dict)
    silhouettes: dict = field(default_factory=dict)

    # ---------- fit ----------
    def fit(self, train: pd.DataFrame) -> "FeatureBuilder":
        c, oc, fc = self.cfg.s["columns"], self.cfg.s["operating_conditions"], self.cfg.s["features"]
        X = train[c["settings"]].values
        self.set_scaler = StandardScaler().fit(X)
        Xs = self.set_scaler.transform(X)
        sample = np.random.default_rng(oc["random_seed"]).choice(len(Xs), min(len(Xs), 5000), replace=False)
        best_k, best_s = 1, -1
        for k in range(2, oc["max_k"] + 1):
            km = KMeans(k, n_init=5, random_state=oc["random_seed"]).fit(Xs)
            s = silhouette_score(Xs[sample], km.labels_[sample])
            self.silhouettes[k] = s
            if s > best_s:
                best_k, best_s = k, s
        self.n_conditions = best_k if best_s >= oc["min_silhouette_for_multi"] else 1
        self.km = KMeans(self.n_conditions, n_init=5, random_state=oc["random_seed"]).fit(Xs)
        tr = train.assign(condition=self.km.labels_)
        self.stats = tr.groupby("condition")[c["sensors"]].agg(["mean", "std"])
        z = self._normalise(tr, c["sensors"])
        sd = z[c["sensors"]].std()
        flat = sd[(sd < fc["drop_if_normalised_std_below"]) | sd.isna()].index.tolist()
        keep = [s for s in c["sensors"] if s not in flat]
        corr = z[keep].corrwith(tr.rul_capped).abs()
        weak = corr[corr < fc["drop_if_abs_corr_with_rul_below"]].index.tolist()
        self.sensors = [s for s in keep if s not in weak]
        self.dropped = {"flat": flat, "uninformative": weak}
        return self

    def _normalise(self, df, sensors):
        out = df.copy()
        for s in sensors:
            mu = out.condition.map(self.stats[(s, "mean")])
            sd = out.condition.map(self.stats[(s, "std")]).replace(0, np.nan)
            out[s] = ((out[s] - mu) / sd).fillna(0.0)
        return out

    # ---------- transform ----------
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        c, fc = self.cfg.s["columns"], self.cfg.s["features"]
        uid, t = self.cfg.id, self.cfg.time
        d = df.sort_values([uid, t]).copy()
        d["condition"] = self.km.predict(self.set_scaler.transform(d[c["settings"]].values))
        d = self._normalise(d, self.sensors)
        g = d.groupby(uid, sort=False)
        feats = {f"{s}_z": d[s] for s in self.sensors}
        for w in fc["rolling_windows"]:
            for s in self.sensors:
                r = g[s].rolling(w, min_periods=1)
                if "mean" in fc["rolling_stats"]:
                    feats[f"{s}_mean{w}"] = r.mean().reset_index(level=0, drop=True)
                if "std" in fc["rolling_stats"]:
                    feats[f"{s}_std{w}"] = r.std().reset_index(level=0, drop=True).fillna(0)
                if "slope" in fc["rolling_stats"]:
                    feats[f"{s}_slope{w}"] = _rolling_slope(d, uid, s, w)
        F = pd.DataFrame(feats, index=d.index)
        if fc.get("include_cycle"):
            F["age_cycles"] = d[t]
        if self.n_conditions > 1:
            for k in range(self.n_conditions):
                F[f"cond_{k}"] = (d.condition == k).astype(int)
        meta = d[[x for x in ["subset", uid, t, "rul", "rul_capped", "condition"] if x in d]]
        return pd.concat([meta, F], axis=1)

    @property
    def summary(self) -> dict:
        return {"n_conditions": self.n_conditions, "best_silhouette": max(self.silhouettes.values()) if self.silhouettes else None,
                "sensors_used": self.sensors, **{f"dropped_{k}": v for k, v in self.dropped.items()}}


def _rolling_slope(d: pd.DataFrame, uid: str, col: str, w: int) -> pd.Series:
    """Least-squares slope of the last w points (trailing window, causal), vectorised with cumulative sums."""
    out = np.zeros(len(d))
    for _, idx in d.groupby(uid, sort=False).indices.items():
        y = d[col].values[idx].astype(float)
        n = len(y); x = np.arange(n, dtype=float)
        cs = lambda a: np.concatenate([[0.0], np.cumsum(a)])  # noqa: E731
        Sx, Sy, Sxx, Sxy = cs(x), cs(y), cs(x * x), cs(x * y)
        hi = np.arange(1, n + 1); lo = np.maximum(0, hi - w); m = hi - lo
        sx, sy, sxx, sxy = Sx[hi] - Sx[lo], Sy[hi] - Sy[lo], Sxx[hi] - Sxx[lo], Sxy[hi] - Sxy[lo]
        den = m * sxx - sx ** 2
        out[idx] = np.where(den > 0, (m * sxy - sx * sy) / np.where(den > 0, den, 1), 0.0)
    return pd.Series(out, index=d.index)
