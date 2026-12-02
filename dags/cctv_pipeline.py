"""Airflow DAG: Bangkok CCTV end-to-end pipeline.

    ingest ─┬─> wet ──────> rain_analysis ──┐
            │                               ├─> aggregate ─> traffic_analysis
            └─> detect_infer ───────────────┘
    scrape ───> wet, rain_analysis

Point AIRFLOW__CORE__DAGS_FOLDER at this folder (or copy the file) and set CCTV_PROJECT_ROOT.
The detector *training* step is intentionally manual (python -m src.cctv.detect train_v2) because labels are
human-corrected; the DAG uses the saved weights models/vehicles_yolo11n_v2.pt.
"""
from __future__ import annotations

import os
import sys
from datetime import datetime

from airflow import DAG

try:  # Airflow 3
    from airflow.providers.standard.operators.python import PythonOperator
except ImportError:  # Airflow 2
    from airflow.operators.python import PythonOperator

ROOT = os.environ.get("CCTV_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)


def _call(module: str, fn: str = "run"):
    def inner():
        import importlib
        try:
            import certifi
            os.environ.setdefault("SSL_CERT_FILE", certifi.where())
        except ImportError:
            pass
        getattr(importlib.import_module(f"src.cctv.{module}"), fn)()
    return inner


with DAG(
    dag_id="bangkok_cctv_pipeline",
    start_date=datetime(2026, 8, 25),
    schedule=None,            # batch dataset; trigger manually
    catchup=False,
    tags=["dsde", "cctv"],
    default_args={"retries": 1},
) as dag:
    ingest = PythonOperator(task_id="ingest_quality", python_callable=_call("ingest"))
    scrape = PythonOperator(task_id="scrape_external", python_callable=_call("scrape"))
    wet = PythonOperator(task_id="wet_classifier", python_callable=_call("wet"))
    detect = PythonOperator(task_id="detect_infer", python_callable=_call("detect", "infer_v2"))
    rain = PythonOperator(task_id="rain_analysis", python_callable=_call("analysis_rain"))
    agg = PythonOperator(task_id="aggregate_duckdb", python_callable=_call("aggregate"))
    traffic = PythonOperator(task_id="traffic_analysis", python_callable=_call("analysis_traffic"))

    ingest >> [wet, detect]
    scrape >> [wet, rain]
    wet >> rain
    [rain, detect] >> agg >> traffic
