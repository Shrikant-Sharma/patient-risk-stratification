from test_load_test import load_test


def test_strict_unrounded_limit():
    for ms, expected in ((500, False), (499.99, True), (500.01, False)):
        row = load_test.summarize(1, 1, [(ms, True, 200)], 1)
        assert (load_test.verdict([row], 500) == "pass") is expected
