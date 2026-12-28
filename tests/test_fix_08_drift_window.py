from unittest.mock import patch

from src import monitoring


def test_incomplete_and_mixed_versions(tmp_path, monkeypatch):
    path = tmp_path / "log.jsonl"
    monkeypatch.setenv("REQUEST_LOG", str(path))
    for version in ("old", "new"):
        monitoring.log_request({}, 0.5, 0.5, 1, version, "test")
    with path.open("ab") as f:
        f.write(b"broken\n{")
    assert len(monitoring.read_log()) == 2
    ref = {"features": {}}
    report = monitoring.current_drift("new", ref)
    assert report["requests_logged"] == 1
    assert report["malformed_records"] == report["pending_records"] == 1
    with patch.object(monitoring.json, "loads", side_effect=AssertionError):
        assert monitoring.current_drift("new", ref) == report
