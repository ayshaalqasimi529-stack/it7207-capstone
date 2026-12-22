# IT7207 Cloud ML Capstone – Workshop Equipment Failure Classifier

A prototype for a Bahrain Polytechnic workshop: a technician enters six machine readings and receives a
predicted failure class (`1` = failure, `0` = no failure) from a model deployed on **Amazon SageMaker**.

The model is a SageMaker built-in **XGBoost** classifier trained on the public synthetic
**UCI AI4I 2020 Predictive Maintenance** dataset. It identifies records labelled as failures from the
current readings; it does **not** forecast whether equipment will fail days later.

## Contents

| Path | What it is |
|---|---|
| `notebooks/01_data_preparation.ipynb` | Data checks, two plots, 70/15/15 stratified split, majority baseline, preprocessing (runs locally / Colab) |
| `notebooks/02_training_and_selection.ipynb` | Two SageMaker training jobs (A and B), validation comparison, model selection (SageMaker notebook instance) |
| `notebooks/03_deployment_and_evaluation.ipynb` | SageMaker model from the saved file, Batch Transform on the test set, real-time endpoint, client tests, evaluation, consistency check, recreation and cleanup |
| `client.py` | Inference client: checks raw readings, applies the saved preprocessing, calls the endpoint |
| `config.py` | Bucket, prefix, instance types (placeholder bucket only – see below) |
| `model/model.tar.gz` | Saved selected model (XGBoost 1.7, 58.5 KB) |
| `model/model_card.json` | Model version, hyperparameters, threshold, feature order, units, Type map, dataset checksum, runtimes, environment |
| `results/` | Metrics, predictions, test table, consistency table, resource use, figures |
| `examples/example_inputs.json` | 6 valid readings (both classes) and 4 invalid readings |
| `tests/test_client.py` | Offline tests for the client (no AWS needed) |
| `data_dictionary.md` | Input fields, units, target and dropped columns |

## Dataset

- **Source:** UCI Machine Learning Repository – AI4I 2020 Predictive Maintenance Dataset,
  DOI [10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C), licence **CC BY 4.0**.
  <https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset>
- **File used:** `ai4i2020.csv`, 10,000 rows × 14 columns.
- **SHA-256:** `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e`
- The raw file is not stored in this repository. Download it from UCI and place it next to notebook 01
  (see `data/README.md`). Check the checksum before running.

## Environment and versions

| Where | Versions |
|---|---|
| Notebook 01 (Google Colab) | Python 3.13.18, pandas 2.2.3, numpy 2.4.6, scikit-learn 1.6.1 |
| Notebooks 02–03 (SageMaker notebook instance, kernel `conda_python3`) | Python 3.10.20, boto3 1.45.5, numpy 1.26.4, pandas 2.3.3, SageMaker SDK 2.189.0, xgboost 1.7.6 (installed in the active kernel) |
| SageMaker containers | Built-in XGBoost `1.7-1`, region `us-east-1`, instance `ml.m5.large` for training, batch and endpoint |

`requirements.txt` lists the packages for running the client, tests and local checks.

## How to reproduce

1. **Prepare data (no AWS):** run `notebooks/01_data_preparation.ipynb` with `ai4i2020.csv` in the same folder.
   It creates `prepared/` (train/validation CSVs in SageMaker format, unlabeled test inputs, test labels,
   `preprocessing.json`) and `figures/`. Zip them as `phase1_outputs.zip`.
2. **Start the AWS Academy sandbox.** Check the remaining budget first. Copy the session bucket name
   (Sandbox → Details → Show → DemoBucket).
3. In the SageMaker notebook instance, upload `config.py`, `client.py`, notebooks 02 and 03 and
   `phase1_outputs.zip`. Open `config.py` and paste the bucket name into `BUCKET`, then save.
   (Alternatively set the `CAPSTONE_BUCKET` environment variable.)
4. **Train and select:** run notebook 02 (Run All). Download `phase2_outputs.zip`
   (selected `model.tar.gz`, `model_card.json`, validation comparison).
5. **Deploy, test, evaluate, recreate, clean up:** run notebook 03 (Run All). Download `phase3_outputs.zip`.
6. **End Lab.** Nothing needs to stay running.

Inference never retrains: notebook 03 uploads the saved `model.tar.gz` and creates the SageMaker model from it.

## Model and training

- **Inputs (fixed order):** Type, Air temperature [K], Process temperature [K], Rotational speed [rpm],
  Torque [Nm], Tool wear [min]. `Type` is encoded L=0, M=1, H=2 (allowed values taken from the training set).
  No scaling (tree model).
- **Dropped:** UDI, Product ID (identifiers) and TWF, HDF, PWF, OSF, RNF (failure modes that would give away the answer).
- **Split:** 70/15/15 stratified, seed 42 → train 7000 (237 failures), validation 1500 (51), test 1500 (51).
- **Hyperparameters (Model A, selected):** `objective=binary:logistic, num_round=150, max_depth=4, eta=0.1,
  subsample=0.8, eval_metric=logloss, seed=42`. Threshold 0.5.
- **Controlled change (Model B):** same settings + `scale_pos_weight=28.54` (= 6763 / 237).
- **Selection rule (set before testing):** highest validation F1 for class 1.

## Results

Validation (used for selection):

| Model | Accuracy | Precision (1) | Recall (1) | F1 (1) | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|
| Majority baseline | 0.966 | 0.000 | 0.000 | 0.000 | 1449 | 0 | 51 | 0 |
| **A: XGBoost standard (selected)** | 0.983 | 0.842 | 0.627 | **0.719** | 1443 | 6 | 19 | 32 |
| B: + scale_pos_weight | 0.973 | 0.577 | 0.804 | 0.672 | 1419 | 30 | 10 | 41 |

Held-out test set, scored by the **deployed** model with SageMaker Batch Transform:

| Model | Accuracy | Precision (1) | Recall (1) | F1 (1) | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|
| Majority baseline | 0.966 | 0.000 | 0.000 | 0.000 | 1449 | 0 | 51 | 0 |
| **Deployed Model A** | **0.985** | **0.892** | **0.647** | **0.750** | 1445 | 4 | 18 | 33 |

Accuracy alone is misleading here: only 3.4% of records are failures, so predicting "no failure" every time
already gives 96.6% accuracy while catching no failures.

Training was run twice on separate days with the same data and seed; both runs gave identical validation metrics.

## Prediction example

```python
import boto3, client
card = client.load_model_card("model/model_card.json")
runtime = boto3.client("sagemaker-runtime")
reading = {"type": "L", "air_temperature_k": 298.9, "process_temperature_k": 310.2,
           "rotational_speed_rpm": 2737, "torque_nm": 8.8, "tool_wear_min": 142}
client.predict(reading, "<endpoint-name>", runtime, card)
# {'ok': True, 'predicted_class': 1, 'label': 'Failure', 'model_score': 0.99122,
#  'model_version': 'v1-A-it7207-a-20261222-130808'}
```

The client checks every reading **before** sending it to AWS: missing field, unsupported Type,
non-numeric value and non-finite value (e.g. infinity) are rejected locally. All 10 recorded cases
(6 valid, 4 invalid) behaved as expected – see `results/client_test_results.csv`.

`model_score` is the raw XGBoost output. It is **not** a calibrated probability; it only ranks how similar a
reading is to the failure records seen in training.

Consistency: the endpoint, the batch job and the saved model loaded locally gave the same scores for six
records (max difference < 5×10⁻⁷) – see `results/consistency_check.csv`. After deleting the endpoint and
recreating it from the same saved model, the same reading returned the same score (0.99122).

## Resource use

| Item | Value |
|---|---|
| Training jobs A and B (ml.m5.large) | 130 s and 129 s |
| Saved model size | 58.5 KB |
| Batch Transform, 1500 records (ml.m5.large) | 110 s run time, 263 s including startup |
| Endpoint creation (ml.m5.large) | 242 s |
| Endpoint latency, 10 requests | mean 17.2 ms, median 13.9 ms, max 39.6 ms |

## Cleanup

Both endpoints and endpoint configurations were deleted and verified by name. The two SageMaker model
definitions could not be deleted with the sandbox role; they run no compute and the sandbox removes them at
End Lab. The saved model, test inputs and batch output were kept in S3 as evidence. Files were exported
before ending each lab session.

## Limitations

- **Dataset:** synthetic records. A random split may place very similar records in train and test, so the
  scores are likely optimistic for real workshop equipment. It also cannot predict failures in advance.
- **Prototype:** recall is 0.65 – about one in three failures is missed at threshold 0.5. The threshold was
  not tuned. The endpoint is deleted after testing, so it must be recreated (notebook 03) before use.

## Configuration and security

No credentials, account IDs or role ARNs are stored in this repository. `config.py` contains only a
placeholder bucket name; the execution role is read from the notebook instance at run time.

## Acknowledgements

- The SageMaker XGBoost workflow follows the IT7207 Module 3 labs (3.1–3.7); the code here was written for
  this dataset and does not include AWS Academy solution notebooks.
- **Generative AI:** with tutor approval, Claude (Anthropic) was used to help draft parts of the notebooks,
  the client, the tests and this README. All code was run, checked and tested by me, and I can explain it.
