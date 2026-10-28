import pytest
from astrorecover.recovery.policy import request_all_missing, request_top_uncertainty


def test_all_missing_policy_returns_all_missing_ids():
    assert request_all_missing([1, 3, 5]) == {1, 3, 5}


def test_uncertainty_policy_returns_top_scored_ids_deterministically():
    result = request_top_uncertainty({1, 2, 3}, {1: 0.4, 2: 0.9, 3: 0.7}, budget=2)
    assert result == {2, 3}


def test_uncertainty_policy_validates_budget():
    with pytest.raises(ValueError):
        request_top_uncertainty({1}, {1: 0.7}, budget=-1)
