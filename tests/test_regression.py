from copy import deepcopy
import json

import pytest

from serving_toolkit.evaluation import grade, paired, score
from serving_toolkit.regression import PROMPTS, compare


def snapshot():
    return {"weights_id": "sha-01", "temperature": 0, "max_tokens": 64,
            "records": [{"id": i, "prompt": p, "token_ids": [12, 13], "finish_reason": "stop",
                         "logprobs": [-0.5, -1.5]} for i, p in enumerate(PROMPTS)]}


def test_greedy_logprob_tolerance():
    original = snapshot()
    candidate = deepcopy(original)
    candidate["records"][0]["logprobs"][1] += 1e-5
    assert compare(original, candidate)["matched_cases"] == 32
    candidate["records"][0]["logprobs"][1] += .1
    assert compare(original, candidate)["cases"][0]["issues"] == ["logprob_tolerance"]


def test_first_difference_only_compare_common_prefix():
    original = snapshot()
    candidate = deepcopy(original)
    candidate["records"][1].update(token_ids=[12, 14], finish_reason="length")
    row = compare(original, candidate)["cases"][1]
    assert row["first_token_difference"] == 1
    assert row["comparable_logprobs"] == 1
    assert set(row["issues"]) == {"token_divergence", "finish_reason"}


@pytest.mark.parametrize("mutation", ["weights", "prompt", "empty"])
def test_incomparable_captures(mutation):
    a, b = snapshot(), snapshot()
    if mutation == "weights":
        b["weights_id"] = "other"
    elif mutation == "empty":
        a["records"] = b["records"] = []
    else:
        b["records"][1]["prompt"] = "new"
    with pytest.raises(ValueError):
        compare(a, b)


def test_unavailable_logprobs_and_corrupt_responses():
    a, b = snapshot(), snapshot()
    b["records"][0]["logprobs"] = None
    b["records"][1]["error"] = "HTTP 500"
    b["records"][2]["token_ids"] = ["12", 13]
    b["records"][3]["logprobs"] = [-1, float("nan")]
    res = compare(a, b)
    assert res["matched_cases"] == 29
    assert res["cases"][0]["comparable_logprobs"] == 0


@pytest.mark.parametrize("task,reply,gold,expected", [
    ("math", "1,234.0", ["1234"], True),
    ("math", "I think 1234", ["1234"], False),
    ("code", "' '", ["'  '"], False),
    ("code", "(1, 2)", ["[1, 2]"], False),
    ("code", "__import__('sys').exit(1)", ["1"], False),
    ("long", "The Yellow Bird!", ["yellow bird"], True),
])
def test_task_scoring(task, reply, gold, expected):
    assert score(task, reply, gold) == expected


def test_evaluation_transport_failure_counts(monkeypatch):
    def fail(*args):
        raise TimeoutError("test timeout")
    monkeypatch.setattr("serving_toolkit.evaluation.post", fail)
    suite = {"records": [{"id": "x", "task": "long", "prompt": "test", "answers": ["one"]}]}
    row = grade("local", "m", "sha", suite)["records"][0]
    assert row["correct"] is False
    assert row["error"] == "test timeout"


def test_paired_blind_review(tmp_path):
    rows = [{"id": f"{task}-{i}", "task": task, "correct": True, "output": "test"}
            for task, n in [("math", 70), ("code", 65), ("long", 65)] for i in range(n)]
    a = {"suite_sha256": "s", "weights_id": "a", "temperature": 0, "max_tokens": 512, "records": rows}
    b = deepcopy(a)
    b["weights_id"] = "b"
    b["records"][-1]["correct"] = False
    paired(a, b, tmp_path / "pair")
    report = json.loads((tmp_path / "pair/paired.json").read_text())
    assert report["tasks"]["long"]["lost_ids"] == ["long-64"]
    assert report["human_status"] == "NOT_RUN"
    review = json.loads((tmp_path / "pair/review-blind.json").read_text())
    assert len(review) == 30
    assert all(r["score_A"] is None and r["reviewer"] is None for r in review)
