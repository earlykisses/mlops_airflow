# Customer Churn MLOps

An end-to-end MLOps project that predicts which telecom customers are likely
to leave (churn). It uses the public **IBM Telco Customer Churn** dataset
(7,043 customers, 21 columns).

What it covers:

- **Reproducible training.** Three models are compared and the best one is
  picked on validation data.
- **Experiment tracking and a model registry** with MLflow.
- **Manual, safe model promotion** using `champion` / `challenger` aliases.
- **Automated retraining** orchestrated by Apache Airflow, with a quality gate.
- **A prediction API** with FastAPI that serves the current champion model.
- **A pytest suite** (25 tests).

---

## Results

### 1. Initial training: model comparison (validation set)

Stratified 70/15/15 split (`random_state=42`): 4,930 train / 1,056 validation / 1,057 test.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Selected |
|---|---|---|---|---|---|---|
| **Gradient Boosting** | 0.8011 | 0.6562 | 0.5250 | 0.5833 | **0.8477** | ✅ |
| Logistic Regression | 0.8059 | 0.6459 | 0.5929 | 0.6182 | 0.8453 | |
| Random Forest | 0.7945 | 0.6413 | 0.5107 | 0.5686 | 0.8391 | |

The winner is the model with the highest validation ROC-AUC, with F1 as the
tie-breaker. ROC-AUC is used because churn is imbalanced (~26.5% churners), so
plain accuracy is misleading.

### 2. Selected model on the untouched test set

| Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| 0.7900 | 0.6439 | 0.4698 | 0.5432 | **0.8343** |

Test confusion matrix:

|  | Predicted: stays | Predicted: churns |
|---|---|---|
| **Actually stayed** | 703 | 73 |
| **Actually churned** | 149 | 132 |

### 3. Automated retraining run by Airflow (evaluated on `batch_002`)

| Metric | Baseline (historical only) | Candidate (historical + batch_001) |
|---|---|---|
| Accuracy | 0.8023 | **0.8098** |
| Precision | 0.6714 | **0.6835** |
| Recall | 0.5018 | **0.5302** |
| F1 | 0.5743 | **0.5972** |
| ROC-AUC | 0.8395 | **0.8426** |

**Quality gate: PASSED.** The candidate did not regress on ROC-AUC or F1, so it
was registered automatically as the `challenger`. Promoting it to `champion`
stays a manual, reviewed step.

> Exact numbers can differ slightly between scikit-learn versions.
> Tested with Python 3.11, scikit-learn 1.9.1 and MLflow 3.18.0.

---

## How it works

```
                 ┌────────────── train.py ──────────────┐
raw CSV ──► validate ──► 70/15/15 split ──► 3 pipelines ──► pick best on validation
                                                           │
                                     test once ◄───────────┘
                                         │
                                         ▼
                      MLflow (mlflow.db + mlruns/)  ──►  register ──► challenger
                                                                        │ manual review
                                                                        ▼
                                                     champion ──► FastAPI /predict

Airflow DAG (customer_churn_retraining)
   historical ──► baseline model ─┐
   historical + batch_001 ──► candidate ─┼─► compare on batch_002 ──► quality gate
                                  │                                      │ pass
                                  └──────────────────────────────────────► register as challenger
```

- **Each saved model is a full `Pipeline(preprocessing → model)`.** Inference
  takes raw customer fields, and imputation, scaling and encoding are learned
  from training rows only, so there is no data leakage.
- **Training never registers or promotes a model.** Promotion is a separate,
  explicit command. It refuses to replace an existing champion without
  `--replace-existing`.
- **The retraining batches are simulated.** `data/retraining/` is a seeded,
  stratified re-partition of the same static dataset (70 / 15 / 15), not real
  future data.

## Project layout

```
mlops_airflow/
├── dags/
│   ├── customer_churn_retraining.py   # Airflow DAG: automated retraining
│   └── hello_airflow.py, dependency_demo.py, retries_and_failure_handling.py  # Airflow practice DAGs
├── data/
│   ├── raw/Telco-Customer-Churn.csv   # source dataset
│   └── retraining/                    # historical.csv, batch_001.csv, batch_002.csv, metadata.json
├── src/
│   ├── config.py             # paths + MLflow settings (local sqlite store)
│   ├── data_loader.py        # load CSV, check required columns
│   ├── preprocessing.py      # validation, X/y split, 70/15/15 split, preprocessor
│   ├── trainer.py            # 3 candidate pipelines
│   ├── evaluator.py          # metrics + model selection
│   ├── predict.py            # load saved pipeline, score raw records
│   ├── model_registry.py     # register / promote / status (CLI)
│   ├── retraining.py         # baseline vs candidate + quality gate + MLflow + registry
│   ├── retraining_data.py    # load + validate the simulated batches
│   ├── promote_challenger.py # helper: promote version 2 (no replace)
│   └── verify_challenger.py  # smoke test: load @champion and predict
├── tests/                    # pytest suite
├── train.py                  # training entry point
├── main.py                   # FastAPI app serving the @champion model
└── requirements.txt
```

These are created when you run the project and are not committed: `.venv/`,
`mlflow.db`, `mlruns/`, `models/*`, `reports/`.

---

## Setup and run

This was built and tested on **Windows**:

- The ML project runs in **cmd with a Python 3.11 venv**.
- **Airflow 3** runs in **WSL (Ubuntu)**, because Airflow does not run natively
  on Windows.

The Airflow DAG calls the project's **Windows** Python
(`.venv\Scripts\python.exe`) from WSL. All ML code and MLflow therefore run on
Windows, and every path MLflow stores stays a Windows path.

> On **macOS / Linux**, run everything in one environment. Use
> `python3.11 -m venv .venv` and `source .venv/bin/activate`, and point the DAG
> at `.venv/bin/python` (see Step 9).

### Prerequisites

- Python **3.11** (`py -3.11 --version`)
- Git
- For the Airflow part: WSL 2 with Ubuntu and **Apache Airflow 3.x** installed
  in its own venv

### Step 1: Clone and enter the project (cmd)

```cmd
git clone https://github.com/earlykisses/mlops_airflow.git
cd mlops_airflow
```

### Step 2: Create the virtual environment and install dependencies

```cmd
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 3: Check the data and run the tests

```cmd
python -m src.data_loader
python -m pytest -q
```

Expected: `Shape: (7043, 21)` and **25 passed**. The tests use temporary
folders and a temporary MLflow database, so they never touch your real one.

### Step 4: Train

```cmd
python train.py
```

This prints the comparison table and the test metrics. It creates `mlflow.db`,
`mlruns\`, `models\churn_pipeline.joblib`, `models\model_metadata.json` and
`reports\model_comparison.csv`.

### Step 5: Register and promote the first model

```cmd
python -m src.model_registry register
python -m src.model_registry promote --version 1
python -m src.model_registry status
```

Expected: `promote` prints `Champion is now version 1 (previous: none)`, and
`status` shows champion version 1.

### Step 6: MLflow UI (second cmd window)

```cmd
cd mlops_airflow
.venv\Scripts\activate
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Open http://localhost:5000.

> Stop the MLflow UI (Ctrl+C) before moving or deleting `mlflow.db`. Windows
> locks the file while the UI is running.

### Step 7: Prediction API

Run this from the project folder, because the API uses the `mlflow.db` in the
current folder:

```cmd
uvicorn main:app --port 8000
```

Open http://localhost:8000/docs and try `POST /predict` with:

```json
{
  "customer_id": "7590-VHVEG",
  "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
  "tenure": 1, "PhoneService": "No", "MultipleLines": "No phone service",
  "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "Yes",
  "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
  "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check", "MonthlyCharges": 29.85, "TotalCharges": 29.85
}
```

`GET /health` returns `{"status": "ok"}`.

### Step 8: Point the DAG at your project folder

In [`dags/customer_churn_retraining.py`](dags/customer_churn_retraining.py),
set `PROJECT_ROOT` to your project folder **as WSL sees it**. For example,
`D:\work\repo\mlops_airflow` becomes:

```python
PROJECT_ROOT = "/mnt/d/work/repo/mlops_airflow"
WINDOWS_PYTHON = f"{PROJECT_ROOT}/.venv/Scripts/python.exe"
```

On macOS / Linux, use `f"{PROJECT_ROOT}/.venv/bin/python"` instead, and drop
the `WSLENV` export from the command.

### Step 9: Start Airflow (WSL terminal)

```cmd
wsl -d Ubuntu
```

```bash
source <path-to-your-airflow-venv>/bin/activate
export AIRFLOW_HOME=<your-airflow-home>
export AIRFLOW__CORE__DAGS_FOLDER=/mnt/d/<path-to>/mlops_airflow/dags
export AIRFLOW__CORE__LOAD_EXAMPLES=False

# Check that WSL can start the project's Windows Python
/mnt/d/<path-to>/mlops_airflow/.venv/Scripts/python.exe -c "import mlflow, sklearn; print('ok')"

# Check that the DAG loads, then start Airflow
airflow dags list-import-errors
airflow standalone
```

Open http://localhost:8080. `airflow standalone` prints the admin password
the first time it starts.

### Step 10: Run the retraining

In the Airflow UI, open **`customer_churn_retraining`** and click **Trigger**.
The task log shows:

- the Baseline vs Candidate table,
- the quality-gate result,
- `Registered candidate model version: 2` if the candidate passed.

It also writes `models\retraining\retraining_report.json`.

### Step 11: Review and promote the challenger (cmd)

```cmd
type models\retraining\retraining_report.json
python -m src.model_registry status
python -m src.model_registry promote --version 2 --replace-existing
python -m src.verify_challenger
```

Restart the API (Step 7) so it loads the new champion.

---

## Troubleshooting

| Problem | Cause / fix |
|---|---|
| `MlflowException: No such artifact: ''` when starting the API | `@champion` points to a model whose files are not on this machine. Delete `mlflow.db` and `mlruns\` (after stopping the MLflow UI), then repeat Steps 4–5. |
| `move`/`del mlflow.db`: *file is being used by another process* | The MLflow UI is still running. Stop it. Check with `netstat -ano \| findstr :5000`. |
| `promote` says *Refused: Version N is already the champion* | This is intended. Add `--replace-existing` after reviewing the metrics. |
| Candidate not registered after the DAG run | The quality gate failed: the candidate had lower ROC-AUC or F1 than the baseline. The baseline is kept on purpose. |
| DAG not visible in Airflow | `AIRFLOW__CORE__DAGS_FOLDER` is not set in that terminal, or there is an import error. Run `airflow dags list-import-errors`. |

## Ports

| Service | URL |
|---|---|
| Airflow | http://localhost:8080 |
| MLflow UI | http://localhost:5000 |
| FastAPI | http://localhost:8000/docs |

## Acknowledgements

- Dataset: IBM Telco Customer Churn (public sample dataset).
- Built while following the KU CS MLOps course material.
