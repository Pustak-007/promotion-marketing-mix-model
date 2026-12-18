"""Robustness check: refit the model on 5 freshly simulated datasets (about 2 to 3 minutes).

Usage:  python scripts/recovery_study.py
Writes outputs/recovery_study.csv, which run_all.py uses for a chart and an Excel sheet.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mmm import config  # noqa: E402
from mmm.recovery import recovery_study, summarise  # noqa: E402

if __name__ == "__main__":
    study = recovery_study()
    config.OUT_DIR.mkdir(parents=True, exist_ok=True)
    study.to_csv(config.OUT_DIR / "recovery_study.csv", index=False)
    print(summarise(study).round(3).to_string(index=False))
