# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
import pytest

from personal_assistant.rituals.models import RitualError


def test_premortem_stores_decision_reasons_and_check_back(svc):
    pid = svc.decisions.add_premortem("Raise a seed round now", ["no traction", "burnout"], "2027-01-15")
    row = svc.decisions.get_premortem(pid)
    assert row["decision"] == "Raise a seed round now"
    assert row["reasons"] == ["no traction", "burnout"]
    assert row["check_back"] == "2027-01-15" and row["status"] == "open"


def test_premortem_validation(svc):
    with pytest.raises(RitualError):
        svc.decisions.add_premortem("x", [], "2027-01-15")  # a pre-mortem needs at least one reason
    with pytest.raises(RitualError):
        svc.decisions.add_premortem("x", ["a"], "2020-01-01")  # past
    with pytest.raises(RitualError):
        svc.decisions.add_premortem("x", ["a"], "not-a-date")
    with pytest.raises(RitualError):
        svc.decisions.add_premortem("x", ["a"] * 11, "2027-01-15")


def test_decision_roundtrip_and_review(svc):
    pid = svc.decisions.add_premortem("Hire now", ["cash runs out"], "2027-01-10")
    did = svc.decisions.add_decision("Hire now", ["hire", "wait"], 70, "2027-01-10", premortem_id=pid)
    row = svc.decisions.get(did)
    assert row["confidence"] == 70 and row["options"] == ["hire", "wait"] and row["outcome"] is None
    assert row["premortem"]["reasons"] == ["cash runs out"]  # shown again at review
    svc.decisions.review(did, "worked", note="two good hires")
    row = svc.decisions.get(did)
    assert row["outcome"] == "worked" and row["outcome_note"] == "two good hires"
    with pytest.raises(RitualError):
        svc.decisions.review(did, "maybe")
    with pytest.raises(RitualError):
        svc.decisions.review(9999, "worked")


# None is no longer "bad": saves a decision with no confidence (test_decision_defaults.py)
@pytest.mark.parametrize("bad", [0, 100, -5, 101, "70", 50.5, True])
def test_confidence_must_be_1_to_99_integer(svc, bad):
    with pytest.raises(RitualError):
        svc.decisions.add_decision("d", ["a"], bad, "2027-01-10")


def test_decision_category_defaults_and_private_tag_only_when_explicit(svc):
    a = svc.decisions.add_decision("d", ["a"], 60, "2027-01-10")
    b = svc.decisions.add_decision("move cities", ["a"], 60, "2027-01-10", category="relationship")
    assert svc.decisions.get(a)["category"] == "general"
    assert svc.decisions.get(b)["category"] == "relationship"
    with pytest.raises(RitualError):
        svc.decisions.add_decision("d", ["a"], 60, "2027-01-10", category="finance")


def _review(svc, conf, outcome):
    d = svc.decisions.add_decision(f"d{conf}{outcome}", ["a"], conf, "2027-01-10")
    svc.decisions.review(d, outcome)


def test_calibration_below_five_says_too_few(svc):
    for conf in (90, 70, 30, 50):
        _review(svc, conf, "worked")
    cal = svc.decisions.calibration()
    assert cal["enough"] is False and cal["reviewed"] == 4
    assert "too few decisions yet" in cal["message"]


def test_calibration_counts_per_bucket(svc):
    for conf, out in [
        (90, "worked"),
        (95, "worked"),
        (70, "worked"),
        (65, "did_not_work"),
        (30, "did_not_work"),
    ]:
        _review(svc, conf, out)
    svc.decisions.add_decision("unreviewed", ["a"], 90, "2027-01-10")  # not counted
    cal = svc.decisions.calibration()
    assert cal["enough"] is True and cal["reviewed"] == 5
    b = {x["range"]: x for x in cal["buckets"]}
    assert (b["81-99"]["n"], b["81-99"]["worked"], b["81-99"]["rate"]) == (2, 2, 1.0)
    assert (b["61-80"]["n"], b["61-80"]["worked"], b["61-80"]["rate"]) == (2, 1, 0.5)
    assert (b["21-40"]["n"], b["21-40"]["worked"], b["21-40"]["rate"]) == (1, 0, 0.0)
    assert b["1-20"]["n"] == 0 and b["1-20"]["rate"] is None
    assert b["41-60"]["n"] == 0
    assert "61-80" in cal["message"]


def test_bucket_edges(svc):
    for conf in (20, 21, 40, 41, 60):
        _review(svc, conf, "worked")
    b = {x["range"]: x["n"] for x in svc.decisions.calibration()["buckets"]}
    assert b == {"1-20": 1, "21-40": 2, "41-60": 2, "61-80": 0, "81-99": 0}
