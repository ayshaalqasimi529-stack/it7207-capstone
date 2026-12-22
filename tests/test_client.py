"""Offline tests for client.py (no AWS needed). Run with:  python -m pytest -q"""
import io
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import client  # noqa: E402

CARD = client.load_model_card(os.path.join(ROOT, "model", "model_card.json"))
EXAMPLES = json.load(open(os.path.join(ROOT, "examples", "example_inputs.json")))


class FakeRuntime:
    """Stands in for the SageMaker runtime client and records every call."""
    def __init__(self, score):
        self.score, self.calls = score, []

    def invoke_endpoint(self, **kwargs):
        self.calls.append(kwargs)
        return {"Body": io.BytesIO(str(self.score).encode())}


@pytest.mark.parametrize("example", EXAMPLES["valid"], ids=lambda e: f"record_{e['record_id']}")
def test_valid_readings_follow_feature_order(example):
    row = client.validate(example["reading"], CARD["type_map"])
    r = example["reading"]
    assert row == [float(CARD["type_map"][r["type"]]), r["air_temperature_k"], r["process_temperature_k"],
                   r["rotational_speed_rpm"], r["torque_nm"], r["tool_wear_min"]]


@pytest.mark.parametrize("example", EXAMPLES["invalid"], ids=lambda e: e["case"])
def test_invalid_readings_never_reach_aws(example):
    rt = FakeRuntime(0.9)
    result = client.predict(example["reading"], "any-endpoint", rt, CARD)
    assert result["ok"] is False
    assert "before sending to AWS" in result["checked_at"]
    assert rt.calls == []


def test_prediction_uses_threshold_and_reports_version():
    rt = FakeRuntime(0.99122)
    res = client.predict(EXAMPLES["valid"][0]["reading"], "ep", rt, CARD)
    assert res["ok"] and res["predicted_class"] == 1 and res["label"] == "Failure"
    assert res["model_version"] == CARD["model_version"]
    assert rt.calls[0]["ContentType"] == "text/csv"

    low = client.predict(EXAMPLES["valid"][3]["reading"], "ep", FakeRuntime(0.000245), CARD)
    assert low["predicted_class"] == 0 and low["label"] == "No failure"


def test_type_is_case_insensitive_and_bool_rejected():
    reading = dict(EXAMPLES["valid"][0]["reading"], type="m")
    assert client.validate(reading, CARD["type_map"])[0] == 1.0
    with pytest.raises(client.InvalidReading):
        client.validate(dict(reading, torque_nm=True), CARD["type_map"])
