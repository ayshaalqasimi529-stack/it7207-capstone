"""
IT7207 Capstone - inference client for the workshop failure classifier.

A technician supplies six raw readings. The client:
  1. checks the readings (on the technician's side, BEFORE anything is sent to AWS),
  2. applies the saved preprocessing (Type L/M/H -> 0/1/2) in the saved feature order,
  3. sends one CSV row to the SageMaker endpoint,
  4. returns the predicted class, the model score and the model version.

The model score is the raw XGBoost output (binary:logistic). It is NOT a calibrated
probability - no calibration was tested - so it should only be read as "higher = more
like the failure records seen in training".
"""
import json
import math

# Friendly input names -> feature names used in training (order matters)
FIELDS = [
    ("type", "Type"),
    ("air_temperature_k", "Air temperature [K]"),
    ("process_temperature_k", "Process temperature [K]"),
    ("rotational_speed_rpm", "Rotational speed [rpm]"),
    ("torque_nm", "Torque [Nm]"),
    ("tool_wear_min", "Tool wear [min]"),
]


class InvalidReading(ValueError):
    """Raised when a reading fails the client-side checks."""


def load_model_card(path="model_card.json"):
    with open(path) as f:
        card = json.load(f)
    expected = [name for _, name in FIELDS]
    if card["feature_order"] != expected:
        raise RuntimeError("Feature order in model_card.json does not match the client.")
    return card


def validate(reading, type_map):
    """Check one raw reading and return the feature row (list of floats) in training order."""
    if not isinstance(reading, dict):
        raise InvalidReading("Reading must be a dictionary of the six inputs.")
    row = []
    for key, name in FIELDS:
        if key not in reading or reading[key] is None or reading[key] == "":
            raise InvalidReading(f"Missing field: {key}")
        value = reading[key]
        if key == "type":
            t = str(value).strip().upper()
            if t not in type_map:
                raise InvalidReading(f"Unsupported Type '{value}' (allowed: {', '.join(type_map)})")
            row.append(float(type_map[t]))
            continue
        if isinstance(value, bool):
            raise InvalidReading(f"{key} must be a number, got {value!r}")
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise InvalidReading(f"{key} must be a number, got {value!r}")
        if not math.isfinite(number):
            raise InvalidReading(f"{key} must be a finite number, got {value!r}")
        row.append(number)
    return row


def to_csv(row):
    return ",".join(repr(float(v)) for v in row)


def predict(reading, endpoint_name, runtime_client, card):
    """Validate, preprocess and send one reading. Invalid input never reaches AWS."""
    try:
        row = validate(reading, card["type_map"])
    except InvalidReading as e:
        return {"ok": False, "error": str(e), "checked_at": "client (before sending to AWS)"}
    response = runtime_client.invoke_endpoint(
        EndpointName=endpoint_name, ContentType="text/csv", Body=to_csv(row))
    score = float(response["Body"].read().decode().strip().split(",")[0])
    predicted = int(score >= card["threshold"])
    return {"ok": True,
            "predicted_class": predicted,
            "label": "Failure" if predicted else "No failure",
            "model_score": round(score, 6),
            "model_version": card["model_version"]}
