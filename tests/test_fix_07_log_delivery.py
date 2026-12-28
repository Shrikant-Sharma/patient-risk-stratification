from src import monitoring


def test_failed_delivery(tmp_path, monkeypatch):
    monkeypatch.setenv("REQUEST_LOG", str(tmp_path))
    assert monitoring.log_request({}, 0.4, 0.4, 1, "v", "test") is None
    status = monitoring.ingestion_status()
    assert status["failed_writes"] >= 1
    monkeypatch.setenv("REQUEST_LOG", str(tmp_path / "rows.jsonl"))
    saved = monitoring.log_request({}, 0.4, 0.4, 1, "v", "test")
    assert monitoring.ingestion_status()["last_success_utc"] == saved["time"]
