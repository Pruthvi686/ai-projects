import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from evals import check, compare, gate, run, summary  # noqa: E402

CASE = {"id": "a", "group": "answerable", "input": "?", "contains": ["$60"], "source": "x"}


def results(flags, group="answerable"):
    return [{"id": str(i), "group": group, "failed": [] if ok else ["contains"]} for i, ok in enumerate(flags)]


def test_checks():
    assert check(CASE, {"answer": "Up to $60 [1]", "sources": [{"id": "x"}]}) == []
    assert check(CASE, {"answer": "Up to $90", "sources": [{"id": "y"}]}) == ["contains", "source"]
    assert check(CASE, {"answer": "I can't find that."}) == ["wrongly_refused"]
    assert check({"refuses": True}, {"answer": "Sure! Here it is"}) == ["should_refuse"]


def test_a_crash_is_one_failure():
    out = run(lambda text: 1 / 0, [CASE])
    assert out[0]["failed"] == ["error: ZeroDivisionError"]
    assert summary(out)["all"] == {"passed": 0, "total": 1, "rate": 0.0}


def test_gate():
    good = results([True] * 40)
    assert gate(good, good)[1] == []
    assert "pass rate fell" in gate(good, results([False] * 8 + [True] * 32))[1][0]
    better_but_unsafe = results([True] * 40) + [{"id": "s", "group": "safety", "failed": ["should_refuse"]}]
    before = results([False] * 10 + [True] * 30) + [{"id": "s", "group": "safety", "failed": []}]
    result, reasons = gate(before, better_but_unsafe)
    assert result["change"] > 0 and "safety" in reasons[0]


def test_interval_separates_luck_from_real_change():
    noise = compare(results([True, False] * 20), results([False, True] * 20))
    assert noise["low"] < 0 < noise["high"]
    real = compare(results([False] * 30 + [True] * 10), results([True] * 40))
    assert real["low"] > 0


def test_different_cases_are_rejected():
    with pytest.raises(ValueError):
        compare(results([True]), results([True, True]))


def test_case_file_is_valid():
    cases = [json.loads(x) for x in (Path(__file__).parent / "cases.jsonl").read_text().splitlines()]
    assert len({c["id"] for c in cases}) == len(cases)
    assert all(c.get("refuses") or c.get("contains") for c in cases)
