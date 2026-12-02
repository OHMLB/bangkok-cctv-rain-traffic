"""Topic 13 — CCTV cameras as a dense rain sensor network.

Uses the wet-road classifier output (daylight frames only: night AUC is weak, see reports/wet_classifier_metrics.json)
Outputs (reports/ + data/processed/):
  wet_slots.parquet          camera x 10-min slot: p_wet (smoothed), wet flag
  fig_rain_coverage_<day>    % of cameras with wet road vs Open-Meteo rain (city mean)
  onsets.parquet / storm_motion.json   rain onset time per camera & fitted storm velocity per day
  drying.parquet             how long roads stay wet after onset, per camera
  rain_map_<day>.gif         animated IDW map of wet-road probability
  findings_rain.json         numbers quoted in the report / video
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RANSACRegressor, LinearRegression
from sklearn.metrics import roc_auc_score

from .config import CAMERA_CSV, EXTERNAL, FIGURES, INTERIM, PROCESSED, REPORTS

LAT0, LON0 = 13.76, 100.53


def to_km(lat, lon):
    return (np.asarray(lon) - LON0) * 111.32 * np.cos(np.radians(LAT0)), (np.asarray(lat) - LAT0) * 110.57


def wet_slots() -> pd.DataFrame:
    w = pd.read_parquet(INTERIM / "wet_pred.parquet")
    w = w[w.daylight].sort_values(["camera_id", "slot"])
    w["p_wet_s"] = w.groupby(["camera_id", w.slot.dt.date]).p_wet.transform(
        lambda s: s.rolling(3, center=True, min_periods=1).median())
    w["wet"] = w.p_wet_s >= 0.5
    w = w.drop_duplicates(["camera_id", "slot"])[["camera_id", "slot", "p_wet", "p_wet_s", "wet"]]
    w.to_parquet(PROCESSED / "wet_slots.parquet", index=False)
    return w


def validate(w: pd.DataFrame, cams: pd.DataFrame) -> dict:
    h = pd.read_parquet(EXTERNAL / "weather_hourly.parquet").sort_values(["camera_id", "ts"])
    h["prev"] = h.groupby("camera_id").precipitation.shift(1)
    x = w.assign(hour=w.slot.dt.floor("h")).groupby(["camera_id", "hour"]).wet.mean().reset_index()
    x = x.merge(h.rename(columns={"ts": "hour"}), on=["camera_id", "hour"])
    x["om_rain"] = ((x.precipitation >= 0.5) | (x.prev >= 0.5)).astype(int)
    res = dict(cam_hour_auc_vs_openmeteo=float(roc_auc_score(x.om_rain, x.wet)),
               cam_hour_spearman=float(spearmanr(x.wet, x.precipitation + x.prev.fillna(0))[0]))
    # daily ranking: city wet share vs Open-Meteo daily total
    d = w.groupby(w.slot.dt.date).wet.mean()
    om = h[(h.ts.dt.hour >= 6) & (h.ts.dt.hour <= 18)].groupby(h.ts.dt.date).precipitation.mean()
    res["daily_spearman"] = float(spearmanr(d, om.reindex(d.index))[0])
    res["daily_wet_share"] = {str(k): round(float(v), 3) for k, v in d.items()}
    res["daily_openmeteo_mm_mean_per_cam_6to18"] = {str(k): round(float(v), 2) for k, v in om.items()}
    # Traffy flood complaints near cameras (1 km) vs camera wet share per day
    t = pd.read_parquet(EXTERNAL / "traffy.parquet")
    t = t[t.description.fillna("").str.contains("น้ำท่วม|น้ำขัง|ท่วม|น้ำรอการระบาย", regex=True)]
    tx, ty = to_km(t.lat, t.lon); cx, cy = to_km(cams.latitude, cams.longitude)
    near = []
    for cid, a, b in zip(cams.camera_id, cx, cy):
        m = np.hypot(tx - a, ty - b) <= 1.0
        for day, n in t[m].groupby(t[m].ts.dt.date).size().items():
            near.append((cid, day, n))
    near = pd.DataFrame(near, columns=["camera_id", "date", "flood_tickets"])
    cw = w.groupby(["camera_id", w.slot.dt.date]).wet.mean().rename("wet_share").reset_index().rename(columns={"slot": "date"})
    cw = cw.merge(near, on=["camera_id", "date"], how="left").fillna({"flood_tickets": 0})
    res["traffy_flood_tickets_total"] = int(len(t))
    res["traffy_spearman_cam_day"] = float(spearmanr(cw.wet_share, cw.flood_tickets)[0])
    res["traffy_mean_tickets_wet_vs_dry_camdays"] = {
        "wet_share>=0.3": float(cw[cw.wet_share >= 0.3].flood_tickets.mean()),
        "wet_share<0.1": float(cw[cw.wet_share < 0.1].flood_tickets.mean())}
    return res


def coverage_plots(w: pd.DataFrame) -> dict:
    m15 = pd.read_parquet(EXTERNAL / "weather_15min.parquet")
    city15 = m15.groupby("ts").precipitation.mean()
    cov = w.groupby("slot").wet.mean()
    peak = {}
    days = sorted(w.slot.dt.date.unique())
    fig, axes = plt.subplots(len(days), 1, figsize=(10, 2.0 * len(days)), sharex=False)
    for ax, day in zip(axes, days):
        c = cov[cov.index.date == day]
        r = city15[(city15.index.date == day) & (city15.index.hour >= 6) & (city15.index.hour <= 18)]
        ax.fill_between(c.index, c.values * 100, color="#4C78A8", alpha=.6, label="% cameras: wet road")
        ax.set_ylim(0, 100); ax.set_ylabel("% wet")
        ax2 = ax.twinx(); ax2.plot(r.index, r.values, color="#E45756", lw=1.5, label="Open-Meteo rain (mm/15min)")
        ax2.set_ylim(0, max(0.6, r.max() * 1.2)); ax.set_title(str(day), fontsize=9, loc="left")
        peak[str(day)] = round(float(c.max() * 100), 1)
    axes[0].legend(loc="upper left", fontsize=7); fig.tight_layout()
    fig.savefig(FIGURES / "rain_coverage_by_day.png", dpi=130); plt.close(fig)
    return {"peak_pct_cameras_wet_by_day": peak}


def onsets(w: pd.DataFrame, cams: pd.DataFrame) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    rows, runs = [], []
    for (cid, day), g in w.groupby(["camera_id", w.slot.dt.date]):
        g = g.sort_values("slot"); wet = g.wet.values; t = g.slot.values
        i = 0
        while i < len(wet):
            if wet[i]:
                j = i
                while j < len(wet) and wet[j]:
                    j += 1
                dry_before = i >= 3 and not wet[i - 3:i].any()
                if dry_before and (j - i) >= 2:
                    rows.append((cid, day, pd.Timestamp(t[i])))
                    runs.append((cid, day, pd.Timestamp(t[i]), (j - i) * 10, j == len(wet)))
                i = j
            else:
                i += 1
    on = pd.DataFrame(rows, columns=["camera_id", "date", "onset"]).merge(cams[["camera_id", "latitude", "longitude"]])
    on["x_km"], on["y_km"] = to_km(on.latitude, on.longitude)
    on.to_parquet(PROCESSED / "onsets.parquet", index=False)
    dry = pd.DataFrame(runs, columns=["camera_id", "date", "onset", "wet_minutes", "censored"])
    dry.to_parquet(PROCESSED / "drying.parquet", index=False)

    motion = {}
    for day, g in on.groupby("date"):
        g = g[(g.onset.dt.hour >= 11) & (g.onset.dt.hour <= 18)]          # afternoon convective storms
        g = g.sort_values("onset").drop_duplicates("camera_id")             # first afternoon onset per camera
        if len(g) < 15:
            continue
        tmin = (g.onset - g.onset.min()).dt.total_seconds() / 60
        X = g[["x_km", "y_km"]].values
        r = RANSACRegressor(LinearRegression(), residual_threshold=30, random_state=0, min_samples=0.5).fit(X, tmin)
        b, c = r.estimator_.coef_                                        # minutes per km (slowness)
        s = np.hypot(b, c)
        inl = r.inlier_mask_
        r2 = float(r.estimator_.score(X[inl], tmin[inl]))
        if s <= 1e-6:
            continue
        speed = 60.0 / s                                                 # km/h
        bearing = (np.degrees(np.arctan2(b, c)) + 360) % 360             # direction of travel (0=N, 90=E)
        motion[str(day)] = dict(n_cameras=int(len(g)), n_inliers=int(inl.sum()), r2_inliers=round(r2, 3),
                                speed_kmh=round(float(speed), 1), heading_deg=round(float(bearing), 0),
                                first_onset=str(g.onset.min().time()), median_onset=str(g.onset.sort_values().iloc[len(g)//2].time()))
    (REPORTS / "storm_motion.json").write_text(json.dumps(motion, indent=1))
    return on, motion, dry


def drying_summary(dry: pd.DataFrame, cams: pd.DataFrame) -> dict:
    d = dry[~dry.censored]
    per = d.groupby("camera_id").wet_minutes.agg(["median", "count"]).query("count >= 2").sort_values("median", ascending=False)
    per = per.merge(cams[["camera_id", "location_en"]], left_index=True, right_on="camera_id")
    per.to_csv(REPORTS / "slow_drying_cameras.csv", index=False)
    return {"median_wet_minutes_after_onset": float(d.wet_minutes.median()),
            "slowest_drying_top5": per.head(5)[["camera_id", "location_en", "median"]].to_dict("records")}


def rain_map_gif(w: pd.DataFrame, cams: pd.DataFrame, day: str, hours=(11, 19)) -> str:
    from PIL import Image
    c = cams.set_index("camera_id")
    cx, cy = to_km(c.latitude, c.longitude)
    pos = pd.DataFrame({"x": cx, "y": cy}, index=c.index)
    gx, gy = np.meshgrid(np.linspace(cx.min() - 1, cx.max() + 1, 120), np.linspace(cy.min() - 1, cy.max() + 1, 110))
    d = w[(w.slot.dt.date.astype(str) == day) & (w.slot.dt.hour >= hours[0]) & (w.slot.dt.hour < hours[1])]
    frames = []
    for slot, g in d.groupby("slot"):
        p = pos.loc[g.camera_id]; v = g.p_wet_s.values
        dist = np.hypot(gx[..., None] - p.x.values, gy[..., None] - p.y.values) + 0.3
        wgt = 1 / dist ** 2; z = (wgt * v).sum(-1) / wgt.sum(-1)
        fig, ax = plt.subplots(figsize=(5, 4.6))
        ax.imshow(z, origin="lower", extent=[gx.min(), gx.max(), gy.min(), gy.max()], cmap="Blues", vmin=0, vmax=1)
        ax.scatter(p.x, p.y, c=v, cmap="Blues", vmin=0, vmax=1, edgecolor="k", s=22)
        ax.set_title(f"Wet-road probability from 100 CCTV — {slot:%d %b %H:%M}", fontsize=9)
        ax.set_xlabel("km east of 100.53°E"); ax.set_ylabel("km north of 13.76°N")
        fig.tight_layout(); fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])); plt.close(fig)
    out = FIGURES / f"rain_map_{day}.gif"
    if frames:
        frames[0].save(out, save_all=True, append_images=frames[1:], duration=250, loop=0)
    return str(out)


def run() -> dict:
    cams = pd.read_csv(CAMERA_CSV)
    w = wet_slots()
    res = {"n_camera_slots_daylight": int(len(w))}
    res["validation"] = validate(w, cams)
    res.update(coverage_plots(w))
    on, motion, dry = onsets(w, cams)
    res["storm_motion"] = motion
    res["drying"] = drying_summary(dry, cams)
    wettest = max(res["validation"]["daily_wet_share"], key=res["validation"]["daily_wet_share"].get)
    res["rain_map_gif"] = rain_map_gif(w, cams, wettest)
    (REPORTS / "findings_rain.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))
    return res


if __name__ == "__main__":
    run()
