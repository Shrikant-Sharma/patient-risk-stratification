import json
from pathlib import Path


def test_no_oversampling_before_search():
    path = Path(__file__).resolve().parents[1] / "notebooks" / "02_modeling.ipynb"
    cells = json.loads(path.read_text())["cells"]
    code = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    assert not ("fit_resample" in code and "RandomizedSearchCV" in code)
    assert "evaluation.honest(True" in code
    compile(code, str(path), "exec")
