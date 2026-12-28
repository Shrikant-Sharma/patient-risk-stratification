import json
from pathlib import Path

from src import monitoring


def test_history_count():
    models = Path(__file__).resolve().parents[1] / "models"
    ref = json.loads((models / "model_metadata.json").read_text())["drift_reference"]
    example = json.loads((models / "known_answers.json").read_text())[0]
    rows = [dict(example, flagged=1)] * 101
    report = monitoring.drift_report(rows, ref)
    assert report["window"] == 100
    assert report["requests_logged"] == 101
