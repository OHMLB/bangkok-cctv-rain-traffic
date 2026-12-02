"""Run the whole Bangkok-CCTV pipeline end-to-end (same steps as dags/cctv_pipeline.py).

    .venv/bin/python run_pipeline.py              # everything
    .venv/bin/python run_pipeline.py --from aggregate
    .venv/bin/python run_pipeline.py --only wet

On macOS python.org builds, set SSL_CERT_FILE to certifi (done automatically below).
"""
import argparse
import os
import time

try:
    import certifi
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
except ImportError:
    pass

from src.cctv import (aggregate, analysis_rain, analysis_traffic, audit, detect, ingest, scrape, truck_reclass, wet)

STEPS = [
    ("ingest", ingest.run),                      # DE: index + quality checks
    ("scrape", scrape.run),                      # required task: external data
    ("wet", wet.run),                            # model B: wet-road classifier
    ("detect_prelabel", detect.prelabel),        # v1 sample + raw teacher labels (defines the 1000-image sample/split)
    ("detect_prelabel_v2", detect.prelabel_v2),  # v2 teacher: 960px + rider->motorcycle  (skip after human correction!)
    ("truck_reclass", truck_reclass.run),        # re-classify teacher 'truck' boxes with our crop classifier
    ("detect_train", detect.train_v2),           # model A: train student v2 (uses labels/vehicles_human if present)
    ("detect_eval", detect.evaluate_v2),         # score vs audited val labels -> reports/vehicle_detector_metrics_v2.json
    ("detect_infer", detect.infer_v2),           # model A: inference on all images
    ("rain", analysis_rain.run),                 # topic 13
    ("aggregate", aggregate.run),                # obs_10min + DuckDB
    ("traffic", analysis_traffic.run),           # topic 1 + daily-rhythm clusters
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start"); ap.add_argument("--only"); ap.add_argument("--skip", nargs="*", default=[])
    a = ap.parse_args()
    names = [n for n, _ in STEPS]
    todo = STEPS
    if a.only:
        todo = [s for s in STEPS if s[0] == a.only]
    elif a.start:
        todo = STEPS[names.index(a.start):]
    for name, fn in todo:
        if name in a.skip:
            continue
        t = time.time(); print(f"\n=== {name} ===")
        fn()
        print(f"=== {name} done in {time.time() - t:.0f}s ===")
