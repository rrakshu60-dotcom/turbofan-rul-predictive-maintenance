"""Config loader — file patterns, column names, label cap, feature windows, model params all come from config/settings.json."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Config:
    s: dict
    root: Path

    def file(self, kind: str, subset: str) -> Path:
        src = self.s["source"]
        return self.root / src["raw_dir"] / src["file_patterns"][kind].format(subset=subset)

    @property
    def id(self):
        return self.s["columns"]["id"]

    @property
    def time(self):
        return self.s["columns"]["time"]

    @property
    def reports(self):
        return self.root / "reports"


def load(config_dir=None, root=None) -> Config:
    d = Path(config_dir or ROOT / "config")
    return Config(json.loads((d / "settings.json").read_text()), Path(root or d.parent))
