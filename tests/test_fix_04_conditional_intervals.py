import importlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
import runpy
import common


def test_interval_scope(monkeypatch):
    saved = {}
    monkeypatch.setattr(common, "save_json", lambda _, data: saved.update(data))
    runpy.run_path(str(common.ROOT / "pipeline" / "02_threshold_and_calibration.py"), run_name="__main__")
    assert "conditional" in saved["at_threshold_out_of_fold"].get("interval_scope", "").lower()
    assert "test_once" in saved
