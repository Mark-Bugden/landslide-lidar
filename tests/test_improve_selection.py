"""Tests for `landslide.improve.selection`: unit means, the M1 guard, the rank rule's tie margin and simplicity
order, the shortlist (R0 plus 3) and the final choice (R0 can win)."""

import pytest

from landslide.improve import selection as SEL
from landslide.improve.config import load_improve_config

CFG = load_improve_config()


def units(**means):
    """Two units per configuration whose mean is the given value."""
    return {c: {"f0_s0": v - 0.001, "f1_s0": v + 0.001} for c, v in means.items()}


def test_unit_means_need_the_same_units():
    assert SEL.unit_means({"R0": {"a": 0.7, "b": 0.8}})["R0"] == pytest.approx(0.75)
    with pytest.raises(ValueError, match="units"):
        SEL.unit_means({"R0": {"a": 0.7}, "D1": {"b": 0.8}})
    with pytest.raises(ValueError, match="no units"):
        SEL.unit_means({"R0": {}})


def test_guard_allows_the_tolerance_and_no_more():
    matched = {"R0": 0.800, "D1": 0.796, "S1": 0.7949, "S2": 0.850}
    assert SEL.guard_eligible(matched, CFG) == {"R0", "D1", "S2"}
    with pytest.raises(KeyError):
        SEL.guard_eligible({"D1": 0.8}, CFG)


def test_rank_ties_go_to_fewer_changes_then_list_order():
    # S1 (2 changes) leads, D1 (1 change) is within 0.005 of it, so D1 ranks first; then S1; W1 and A1 (3 each) tie
    # with each other and go in list order; S2 is clearly last.
    score = {"D1": 0.796, "S1": 0.800, "W1": 0.790, "A1": 0.791, "S2": 0.700}
    assert SEL.rank(score, score, CFG) == ["D1", "S1", "W1", "A1", "S2"]
    # Outside the margin, the higher score wins regardless of simplicity.
    assert SEL.rank({"D1": 0.790, "S1": 0.800}, ["D1", "S1"], CFG) == ["S1", "D1"]
    with pytest.raises(KeyError):
        SEL.rank({"Z9": 0.8}, ["Z9"], CFG)


def test_shortlist_is_r0_plus_three_eligible():
    score = units(R0=0.70, D1=0.75, S1=0.80, S2=0.79, W1=0.81, A1=0.78, A2=0.82, B1=0.60, P1=0.77)
    matched = units(R0=0.78, D1=0.79, S1=0.80, S2=0.80, W1=0.80, A1=0.80, A2=0.70, B1=0.80, P1=0.80)
    out = SEL.shortlist(score, matched, CFG)
    assert out["excluded_by_guard"] == ["A2"]           # the best score, but below R0's matched-pair AUC - 0.005
    # W1 (0.81) is more than the margin above S1 (0.80), so it ranks first despite its extra change.
    assert out["shortlist"] == ["R0", "W1", "S1", "S2"]
    assert "R0" not in out["ranked"]


def test_final_choice_can_be_r0():
    score = units(R0=0.800, S1=0.803, W1=0.790)
    matched = units(R0=0.78, S1=0.79, W1=0.79)
    out = SEL.choose_final(score, matched, CFG)
    assert out["chosen"] == "R0" and out["new_model"] is False      # within the margin, R0 is the simplest
    out = SEL.choose_final(units(R0=0.800, S1=0.810, W1=0.790), matched, CFG)
    assert out["chosen"] == "S1" and out["new_model"] is True
    with pytest.raises(ValueError):
        SEL.choose_final(units(R0=0.8, S1=0.8), units(R0=0.8), CFG)
