"""Build the analysis tables (camera x 10-min slot) and load everything into DuckDB.

obs_10min: camera_id, slot, date, hour, daylight, weekend,
           n_vehicles, n_car, n_motorcycle, n_bus, n_truck, pcu, congestion_idx, pcu4, congestion4 (headline),
           p_wet, wet, rain_mm_15 (Open-Meteo, at the camera), rain_mm_h
"""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from .config import CAMERA_CSV, DB_PATH, EXTERNAL, INTERIM, PROCESSED

PCU = {"car": 1.0, "motorcycle": 0.33, "bus": 2.5, "truck": 2.0}   # passenger-car units (Thai DOH-style weights)


def build() -> pd.DataFrame:
    img = pd.read_parquet(INTERIM / "images.parquet")
    img = img[img.is_valid][["camera_id", "slot", "path"]].drop_duplicates(["camera_id", "slot"])
    det = pd.read_parquet(INTERIM / "detections.parquet")
    det["pcu"] = det.cls_name.map(PCU)
    cnt = det.pivot_table(index=["camera_id", "slot"], columns="cls_name", values="conf", aggfunc="count", fill_value=0)
    cnt.columns = [f"n_{c}" for c in cnt.columns]
    cnt["pcu"] = det.groupby(["camera_id", "slot"]).pcu.sum()
    obs = img.merge(cnt.reset_index(), on=["camera_id", "slot"], how="left").fillna(0)
    for c in ["n_car", "n_motorcycle", "n_bus", "n_truck"]:
        if c not in obs:
            obs[c] = 0
    obs["n_vehicles"] = obs[["n_car", "n_motorcycle", "n_bus", "n_truck"]].sum(1)
    # congestion index: vehicles in frame relative to that camera's own 95th percentile (0..~1)
    p95 = obs.groupby("camera_id").pcu.transform(lambda s: max(s.quantile(.95), 1))
    obs["congestion_idx"] = (obs.pcu / p95).clip(upper=1.5)
    # 4-wheel congestion (cars/bus/truck only): HEADLINE outcome, because the label audit showed motorcycle recall
    # collapses on wet frames (41% dry -> 9% wet), so motorcycle counts are not comparable across wet/dry
    obs["pcu4"] = obs.n_car * PCU["car"] + obs.n_bus * PCU["bus"] + obs.n_truck * PCU["truck"]
    p95_4 = obs.groupby("camera_id").pcu4.transform(lambda s: max(s.quantile(.95), 1))
    obs["congestion4"] = (obs.pcu4 / p95_4).clip(upper=1.5)

    wet = pd.read_parquet(INTERIM / "wet_pred.parquet")[["camera_id", "slot", "p_wet", "daylight"]].drop_duplicates(["camera_id", "slot"])
    ws = PROCESSED / "wet_slots.parquet"
    obs = obs.merge(wet, on=["camera_id", "slot"], how="left")
    if ws.exists():
        obs = obs.merge(pd.read_parquet(ws)[["camera_id", "slot", "p_wet_s", "wet"]], on=["camera_id", "slot"], how="left")
    m15 = pd.read_parquet(EXTERNAL / "weather_15min.parquet").rename(columns={"ts": "q", "precipitation": "rain_mm_15"})
    obs["q"] = obs.slot.dt.floor("15min")
    obs = obs.merge(m15[["camera_id", "q", "rain_mm_15"]], on=["camera_id", "q"], how="left").drop(columns="q")
    h = pd.read_parquet(EXTERNAL / "weather_hourly.parquet").rename(columns={"ts": "hr", "precipitation": "rain_mm_h"})
    obs["hr"] = obs.slot.dt.floor("h")
    obs = obs.merge(h[["camera_id", "hr", "rain_mm_h"]], on=["camera_id", "hr"], how="left").drop(columns="hr")
    obs["date"] = obs.slot.dt.date
    obs["hour"] = obs.slot.dt.hour
    obs["dow"] = obs.slot.dt.day_name()
    obs["weekend"] = obs.slot.dt.dayofweek >= 5
    obs = obs.drop(columns="path")
    obs.to_parquet(PROCESSED / "obs_10min.parquet", index=False)
    print(f"[aggregate] obs_10min rows={len(obs)}")
    return obs


def load_duckdb() -> None:
    con = duckdb.connect(str(DB_PATH))
    tables = {
        "cameras": CAMERA_CSV, "images": INTERIM / "images.parquet", "detections": INTERIM / "detections.parquet",
        "wet_pred": INTERIM / "wet_pred.parquet", "obs_10min": PROCESSED / "obs_10min.parquet",
        "weather_hourly": EXTERNAL / "weather_hourly.parquet", "weather_15min": EXTERNAL / "weather_15min.parquet",
        "traffy": EXTERNAL / "traffy.parquet", "sun": EXTERNAL / "sun.parquet",
        "geocode": EXTERNAL / "geocode_from_to.parquet", "osm_roads": EXTERNAL / "osm_roads.parquet",
        "onsets": PROCESSED / "onsets.parquet",
        "camera_clusters": PROCESSED / "camera_clusters.parquet",
    }
    for name, path in tables.items():
        if not path.exists():
            continue
        fn = "read_csv_auto" if str(path).endswith(".csv") else "read_parquet"
        con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM {fn}('{path}')")
    print("[duckdb]", con.execute("SELECT table_name, estimated_size FROM duckdb_tables()").fetchall())
    con.close()


def run():
    build(); load_duckdb()


if __name__ == "__main__":
    run()
