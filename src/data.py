"""Load a C-MAPSS-style subset (train run-to-failure, test truncated, true RUL for test) and build RUL labels."""
from __future__ import annotations

import pandas as pd

from .config import Config


class SchemaError(ValueError):
    pass


def read_table(cfg: Config, path) -> pd.DataFrame:
    src, c = cfg.s["source"], cfg.s["columns"]
    if src.get("header"):
        df = pd.read_csv(path, sep=src["separator"], engine="python")
    else:
        df = pd.read_csv(path, sep=src["separator"], header=None, engine="python")
        df = df.dropna(axis=1, how="all")                    # trailing separators create empty columns
        order = c["order_when_no_header"]
        if df.shape[1] != len(order):
            raise SchemaError(f"{path}: {df.shape[1]} columns but config lists {len(order)} in order_when_no_header")
        df.columns = order
    need = [c["id"], c["time"], *c["settings"], *c["sensors"]]
    missing = [x for x in need if x not in df.columns]
    if missing:
        raise SchemaError(f"{path}: missing columns {missing}")
    return df[need].astype({c["id"]: int, c["time"]: int})


def load_subset(cfg: Config, subset: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (train, test) with columns rul (true, uncapped) and rul_capped."""
    cap = cfg.s["labels"]["rul_cap"]
    uid, t = cfg.id, cfg.time
    train = read_table(cfg, cfg.file("train", subset))
    train["rul"] = train.groupby(uid)[t].transform("max") - train[t]
    test = read_table(cfg, cfg.file("test", subset))
    rul_end = pd.read_csv(cfg.file("rul", subset), sep=cfg.s["source"]["separator"], header=None, engine="python").dropna(axis=1, how="all").iloc[:, 0]
    units = sorted(test[uid].unique())
    if len(rul_end) != len(units):
        raise SchemaError(f"{subset}: {len(rul_end)} true-RUL rows but {len(units)} test units")
    end = pd.Series(rul_end.values, index=units)
    test["rul"] = test[uid].map(end) + test.groupby(uid)[t].transform("max") - test[t]
    for d in (train, test):
        d["rul_capped"] = d.rul.clip(upper=cap)
        d.insert(0, "subset", subset)
    return train, test


def validate(train: pd.DataFrame, test: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    uid, t = cfg.id, cfg.time
    def consecutive(d):
        return int((d.groupby(uid)[t].apply(lambda s: (s.diff().dropna() != 1).sum())).sum())
    return pd.DataFrame([
        ("train units", train[uid].nunique()), ("test units", test[uid].nunique()),
        ("train rows", len(train)), ("test rows", len(test)),
        ("non-consecutive cycles (train)", consecutive(train)), ("non-consecutive cycles (test)", consecutive(test)),
        ("missing values", int(train.isna().sum().sum() + test.isna().sum().sum())),
        ("train: every unit ends at RUL 0", int((train.groupby(uid).rul.min() != 0).sum())),
        ("test: min true RUL at last cycle", int(test.groupby(uid).rul.min().min())),
    ], columns=["check", "value"])
