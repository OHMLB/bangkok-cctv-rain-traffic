"""Required task: additional data collection (web APIs / scraping).

Sources (all saved under data/external/):
  1. Open-Meteo  – historical weather per camera location (hourly + 15-minute)
  2. OSM Overpass – road class / lanes / oneway / name around each camera
  3. Nominatim   – geocode the "From X towards Y" place names (for inbound/outbound)
  4. Traffy Fondue – Bangkok citizen complaints during 25–31 Aug 2026 (floods, roads, traffic)
  5. Sunrise-Sunset API – civil twilight times (day / night labelling)
"""
from __future__ import annotations

import json
import re
import time

import numpy as np
import pandas as pd
import requests

from .config import CAMERA_CSV, END_DATE, EXTERNAL, START_DATE, TZ

UA = {"User-Agent": "cctv-course-project/1.0 (student data science project)"}


def cameras() -> pd.DataFrame:
    return pd.read_csv(CAMERA_CSV)


# ---------------------------------------------------------------- 1. weather
def weather() -> None:
    cams = cameras()
    hourly, m15 = [], []
    for i in range(0, len(cams), 25):  # batch locations per request
        chunk = cams.iloc[i:i + 25]
        lat = ",".join(chunk.latitude.astype(str)); lon = ",".join(chunk.longitude.astype(str))
        r = requests.get("https://archive-api.open-meteo.com/v1/archive", params=dict(
            latitude=lat, longitude=lon, start_date=START_DATE, end_date=END_DATE, timezone=TZ,
            hourly="precipitation,rain,temperature_2m,relative_humidity_2m,cloud_cover"), headers=UA, timeout=60)
        r.raise_for_status()
        js = r.json(); js = js if isinstance(js, list) else [js]
        for cam_id, j in zip(chunk.camera_id, js):
            d = pd.DataFrame(j["hourly"]); d["camera_id"] = cam_id; hourly.append(d)
        r = requests.get("https://historical-forecast-api.open-meteo.com/v1/forecast", params=dict(
            latitude=lat, longitude=lon, start_date=START_DATE, end_date=END_DATE, timezone=TZ,
            minutely_15="precipitation,rain"), headers=UA, timeout=60)
        if r.ok:
            js = r.json(); js = js if isinstance(js, list) else [js]
            for cam_id, j in zip(chunk.camera_id, js):
                d = pd.DataFrame(j["minutely_15"]); d["camera_id"] = cam_id; m15.append(d)
        time.sleep(1)
    h = pd.concat(hourly).rename(columns={"time": "ts"}); h["ts"] = pd.to_datetime(h["ts"])
    h.to_parquet(EXTERNAL / "weather_hourly.parquet", index=False)
    if m15:
        m = pd.concat(m15).rename(columns={"time": "ts"}); m["ts"] = pd.to_datetime(m["ts"])
        m.to_parquet(EXTERNAL / "weather_15min.parquet", index=False)
    print(f"[weather] hourly={len(h)} rows, 15min={sum(map(len, m15))} rows")


# ---------------------------------------------------------------- 2. OSM roads
MAJOR = ["motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential"]


OVERPASS = ["https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter",
            "https://maps.mail.ru/osm/tools/overpass/api/interpreter"]


def osm_roads(radius_m: int = 50, max_tries: int = 12) -> None:
    """ONE bulk Overpass query for all 100 cameras (public servers are often at capacity),
    then assign each road way to the nearest camera."""
    cams = cameras()
    parts = "".join(f"way(around:{radius_m},{c.latitude},{c.longitude})[highway];" for c in cams.itertuples())
    q = f"[out:json][timeout:180];({parts});out tags center;"
    js = None
    for attempt in range(max_tries):
        url = OVERPASS[attempt % len(OVERPASS)]
        try:
            r = requests.post(url, data={"data": q}, headers=UA, timeout=200)
            if r.ok:
                js = r.json(); break
            print(f"[osm] {url} -> {r.status_code}, retrying")
        except Exception as e:
            print(f"[osm] {url} -> {e!r}, retrying")
        time.sleep(min(60, 10 * (attempt + 1)))
    if js is None:
        raise RuntimeError("Overpass unavailable - rerun later: python -m src.cctv.scrape osm_roads")
    ways = pd.DataFrame([dict(lat=w["center"]["lat"], lon=w["center"]["lon"], **w["tags"])
                         for w in js["elements"] if "center" in w])
    ways = ways[ways.highway.isin(MAJOR)]
    out = []
    for c in cams.itertuples():
        d_m = np.hypot((ways.lon - c.longitude) * 108_000, (ways.lat - c.latitude) * 110_570)
        near = ways[d_m <= radius_m * 3].assign(rank=lambda x: x.highway.map(MAJOR.index)).sort_values(["rank"])
        best = near.iloc[0] if len(near) else pd.Series(dtype=object)
        names = set(near.get("name", pd.Series(dtype=object)).dropna())
        out.append(dict(camera_id=c.camera_id, highway=best.get("highway"), road_name=best.get("name"),
                        road_name_en=best.get("name:en"), lanes=pd.to_numeric(best.get("lanes"), errors="coerce"),
                        oneway=best.get("oneway") == "yes", n_major_ways=int(len(near)),
                        is_intersection=len(names) > 1))
    pd.DataFrame(out).to_parquet(EXTERNAL / "osm_roads.parquet", index=False)
    print(f"[osm] {len(out)} cameras, {len(ways)} ways")


# ---------------------------------------------------------------- 3. geocoding
FROM_TO = re.compile(r"From\s+(.+?)(?:\s+towards\s+(.+))?$", re.I)


def _clean_place(s: str | None) -> str | None:
    if not s:
        return None
    s = re.sub(r"\(.*?\)", "", s).strip(" .")
    return s or None


def geocode() -> None:
    cams = cameras()
    rows, cache = [], {}
    for c in cams.itertuples():
        m = FROM_TO.match(str(c.location_detail_en).strip())
        frm, to = (_clean_place(m[1]), _clean_place(m[2])) if m else (None, None)
        rec = dict(camera_id=c.camera_id, from_name=frm, to_name=to)
        for key, name in (("from", frm), ("to", to)):
            if not name:
                continue
            if name not in cache:
                r = requests.get("https://nominatim.openstreetmap.org/search", headers=UA, timeout=30, params=dict(
                    q=f"{name}, Bangkok", format="json", limit=1, countrycodes="th",
                    viewbox="100.30,13.95,100.90,13.50", bounded=1))
                cache[name] = r.json()[0] if r.ok and r.json() else None
                time.sleep(1.1)  # Nominatim usage policy: max 1 req/s
            g = cache[name]
            rec[f"{key}_lat"] = float(g["lat"]) if g else None
            rec[f"{key}_lon"] = float(g["lon"]) if g else None
            rec[f"{key}_osm_name"] = g.get("display_name") if g else None
        rows.append(rec)
    pd.DataFrame(rows).to_parquet(EXTERNAL / "geocode_from_to.parquet", index=False)
    ok = pd.DataFrame(rows)
    print(f"[geocode] from ok={ok.get('from_lat').notna().sum()} to ok={ok.get('to_lat', pd.Series()).notna().sum()} / {len(ok)}")


# ---------------------------------------------------------------- 4. Traffy Fondue
def traffy() -> None:
    url = "https://publicapi.traffy.in.th/share/teamchadchart/search"
    rows = []
    for day in pd.date_range(START_DATE, END_DATE):
        d0, d1 = day.strftime("%Y-%m-%d"), (day + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        offset = 0
        while True:
            r = requests.get(url, params=dict(start=d0, end=d1, limit=1000, offset=offset), headers=UA, timeout=60)
            r.raise_for_status(); res = r.json().get("results", [])
            rows += res
            if len(res) < 1000:
                break
            offset += 1000
            time.sleep(0.5)
    df = pd.DataFrame(rows).drop_duplicates("ticket_id")
    df["lon"] = pd.to_numeric(df.coords.str[0], errors="coerce")
    df["lat"] = pd.to_numeric(df.coords.str[1], errors="coerce")
    df["ts"] = pd.to_datetime(df.timestamp, utc=True, format="mixed").dt.tz_convert(TZ).dt.tz_localize(None)
    df["problem_types"] = df.problem_type_abdul.apply(lambda x: ",".join([t for t in (x or []) if t]))
    keep = ["ticket_id", "ts", "lat", "lon", "problem_types", "state", "address", "description"]
    df = df[keep][(df.ts >= START_DATE) & (df.ts < pd.Timestamp(END_DATE) + pd.Timedelta(days=1))]
    df.to_parquet(EXTERNAL / "traffy.parquet", index=False)
    print(f"[traffy] {len(df)} tickets")


# ---------------------------------------------------------------- 5. sun times
def sun() -> None:
    rows = []
    for day in pd.date_range(START_DATE, END_DATE):
        r = requests.get("https://api.sunrise-sunset.org/json", headers=UA, timeout=30, params=dict(
            lat=13.7563, lng=100.5018, date=day.strftime("%Y-%m-%d"), formatted=0, tzid=TZ))
        j = r.json()["results"]
        rows.append(dict(date=day.date(), **{k: pd.Timestamp(j[k]).tz_localize(None) for k in
                                             ("sunrise", "sunset", "civil_twilight_begin", "civil_twilight_end")}))
        time.sleep(0.5)
    pd.DataFrame(rows).to_parquet(EXTERNAL / "sun.parquet", index=False)
    print(f"[sun] {len(rows)} days")


def run() -> None:
    for fn in (weather, sun, traffy, osm_roads, geocode):
        try:
            fn()
        except Exception as e:  # keep going; each source is independent
            print(f"[scrape] {fn.__name__} failed: {e!r}")


if __name__ == "__main__":
    import sys
    fns = {f.__name__: f for f in (weather, sun, traffy, osm_roads, geocode)}
    for name in (sys.argv[1:] or fns):
        fns[name]()
