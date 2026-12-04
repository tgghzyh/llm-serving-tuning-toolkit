from serving_toolkit.selection import choose
import pytest


def test_all_rounds_must_pass():
    good = dict(success=10, error_rate=0, ttft_ms={"p95": 9}, goodput_rps=6)
    slo = dict(min_success=10, max_error_rate=0, ttft_ms=10)
    result = choose({"fast": [good, dict(good, error_rate=0.1)],
                     "repeatable": [good, good], "incomplete": [good]}, slo, 2)
    assert result["winner"] == "repeatable"
    assert choose({"x": []}, slo, 1)["winner"] is None


def test_missing_tpot_is_only_ok_for_one_token_workload():
    row = dict(success=1, error_rate=0, tpot_ms={"p95": None}, goodput_rps=1)
    slo = dict(min_success=1, max_error_rate=0, tpot_ms=1)
    assert choose({"test": [row]}, slo, 1)["winner"] is None
    assert choose({"test": [dict(row, single_token_workload=True)]}, slo, 1)["winner"] == "test"


def test_nan_is_not_a_latency_budget():
    with pytest.raises(ValueError, match="ttft_ms"):
        choose({}, dict(min_success=1, max_error_rate=0, ttft_ms=float("nan")), 1)
