import json
from importlib import import_module
from pathlib import Path
from unittest.mock import patch


def test_no_oversampling_before_search():
    path = Path(__file__).resolve().parents[1] / "notebooks" / "02_modeling.ipynb"
    cells = json.loads(path.read_text())["cells"]
    code = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    assert not ("fit_resample" in code and "RandomizedSearchCV" in code)
    assert "evaluation.honest(True" in code
    compile(code, str(path), "exec")


def test_modeling_split_order(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    path = root / "notebooks" / "02_modeling.ipynb"
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    cell = next(c for c in cells if c["cell_type"] == "code")

    monkeypatch.chdir(root)
    monkeypatch.syspath_prepend(str(root / "pipeline"))
    evaluation = import_module("01_evaluate")
    X, y = list(range(20)), [0, 1] * 10
    monkeypatch.setattr(evaluation.c, "load_heart", lambda: (X, y))
    X_train, X_test, y_train, y_test = evaluation.c.split(X, y)
    result = ({"nested_auc_mean_of_folds": 0.5}, None, None)
    with patch.object(evaluation, "honest", return_value=result) as honest:
        exec("".join(cell["source"]), {})
    honest.assert_called_once_with(True, X_train, y_train, X_test, y_test)
