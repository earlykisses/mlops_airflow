from datetime import datetime, timezone

from airflow.sdk import dag, task

# Airflow runs in WSL, but the ML code runs on Windows Python 3.11
# so MLflow paths stay Windows paths (same as train.py from cmd).
PROJECT_ROOT = "/mnt/d/aiops_class_airflow/KU-CS-MLOPS/customer-churn-mlops"
WINDOWS_PYTHON = f"{PROJECT_ROOT}/.venv/Scripts/python.exe"


@dag(
    dag_id="customer_churn_retraining",
    schedule=None,  # manual trigger while testing
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    catchup=False,
    tags=["mlops", "customer-churn"],
)
def customer_churn_retraining():

    @task.bash
    def run_retraining():
        # PYTHONUTF8 is passed to the Windows process via WSLENV so
        # printed output can't fail on Windows console encoding.
        return (
            f'cd "{PROJECT_ROOT}" && '
            f'export PYTHONUTF8=1 WSLENV=PYTHONUTF8 && '
            f'"{WINDOWS_PYTHON}" -m src.retraining'
        )

    run_retraining()


customer_churn_retraining()