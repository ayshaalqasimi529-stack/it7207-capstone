# Data dictionary

## Model inputs (in this exact order)

| # | Feature (training name) | Client field | Unit / values | Preprocessing |
|---|---|---|---|---|
| 1 | Type | `type` | L, M or H (product quality: low, medium, high) | Encoded L=0, M=1, H=2; other values rejected |
| 2 | Air temperature [K] | `air_temperature_k` | Kelvin | none |
| 3 | Process temperature [K] | `process_temperature_k` | Kelvin | none |
| 4 | Rotational speed [rpm] | `rotational_speed_rpm` | revolutions per minute | none |
| 5 | Torque [Nm] | `torque_nm` | newton-metres | none |
| 6 | Tool wear [min] | `tool_wear_min` | minutes | none |

Every numeric field must be present, numeric and finite (checked by `client.py` before calling AWS).

## Target

| Column | Values |
|---|---|
| Machine failure | 1 = failure, 0 = no failure (3.39% of records are failures) |

## Columns not used

| Column | Reason |
|---|---|
| UDI, Product ID | Identifiers |
| TWF, HDF, PWF, OSF, RNF | Failure-mode flags – they reveal the target |

## Observed ranges (full dataset)

| Feature | Min | Max |
|---|---|---|
| Air temperature [K] | 295.3 | 304.5 |
| Process temperature [K] | 305.7 | 313.8 |
| Rotational speed [rpm] | 1168 | 2886 |
| Torque [Nm] | 3.8 | 76.6 |
| Tool wear [min] | 0 | 253 |
