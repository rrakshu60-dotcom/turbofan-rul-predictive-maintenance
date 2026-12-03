"""python run_pipeline.py [--download] [--subsets FD001 FD003] [--config-dir DIR]"""
import argparse
import subprocess
import sys

from src import config, report

p = argparse.ArgumentParser(); p.add_argument("--subsets", nargs="*"); p.add_argument("--config-dir"); p.add_argument("--download", action="store_true")
a = p.parse_args()
cfg = config.load(a.config_dir)
if a.download:
    subprocess.run([sys.executable, "scripts/kaggle_download.py", "--config", str(cfg.root / "config/settings.json")], check=True)
report.run_all(cfg, a.subsets)
print((cfg.reports / "findings.md").read_text())
