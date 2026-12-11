"""
Checks for step 10, the load test. They need no network: the timetable and the arithmetic are
checked with a stand-in for the API, and the request log is checked with the test client.
"""
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("REQUEST_LOG", str(Path(tempfile.mkdtemp()) / "requests.jsonl"))

spec = importlib.util.spec_from_file_location("load_test", ROOT / "pipeline" / "10_load_test.py")
load_test = importlib.util.module_from_spec(spec)
spec.loader.exec_module(load_test)


def test_percentile_matches_numpy():
    values = list(np.random.default_rng(0).gamma(2.0, 30.0, size=997))
    for q in (50, 95, 99):
        assert abs(load_test.percentile(values, q) - float(np.percentile(values, q))) < 1e-9


def test_the_timetable_sends_every_request_and_counts_errors():
    def send(i):
        return (i % 5 != 0), (200 if i % 5 else 503)      # every fifth request fails
    row = load_test.run_level(send, rate=50, seconds=1)
    assert row["sent"] == 50
    assert row["errors"] == 10 and row["answered"] == 40
    assert row["errors_by_kind"] == {"503": 10}
    assert row["error_rate"] == 0.2
    assert row["median_ms"] is not None and row["p95_ms"] >= row["median_ms"]


def test_an_exception_is_an_error_not_a_crash():
    def send(i):
        raise TimeoutError
    row = load_test.run_level(send, rate=20, seconds=1)
    assert row["sent"] == 20 and row["errors"] == 20 and row["errors_by_kind"] == {"TimeoutError": 20}
    assert row["median_ms"] is None


def test_the_verdict():
    good = {"requests_per_second_asked": 5, "errors": 0, "p95_ms": 40.0}
    slow = {"requests_per_second_asked": 50, "errors": 0, "p95_ms": 900.0}
    broken = {"requests_per_second_asked": 20, "errors": 1, "p95_ms": 30.0}
    assert load_test.verdict([good], 500) == "pass"
    assert load_test.verdict([good, slow], 500) == "fail at 50 a second"
    assert load_test.verdict([good, broken], 500) == "fail at 20 a second"
    assert load_test.verdict([good], None).startswith("no limit set")


def test_a_live_address_gets_the_light_levels_and_a_guard():
    assert load_test.options(["--light"]) == ([2, 5, 10], 20)
    assert load_test.options([]) == ([10, 50, 100, 200], 15)
    try:
        load_test.options(["--levels", "100", "--seconds", "600"])
    except SystemExit:
        pass
    else:
        raise AssertionError("60,000 requests should be refused")


def test_load_test_requests_stay_out_of_the_request_log():
    from fastapi.testclient import TestClient
    from src import monitoring
    from src.app import app
    patient = json.loads((ROOT / "models" / "known_answers.json").read_text(encoding="utf-8"))[0]["features"]
    log = Path(os.environ["REQUEST_LOG"])
    before = log.read_text(encoding="utf-8").count("\n") if log.exists() else 0
    with TestClient(app) as client:
        assert client.post("/predict", json=patient, headers={"X-Check": "load-test"}).status_code == 200
    after = log.read_text(encoding="utf-8").count("\n") if log.exists() else 0
    assert after == before
    assert monitoring is not None
