"""Topic 1 (rain x congestion) and daily-rhythm clustering of the 100 cameras.

Outputs: reports/findings_traffic.json, reports/figures/*.png, data/processed/camera_clusters.parquet
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from .config import CAMERA_CSV, EXTERNAL, FIGURES, PROCESSED, REPORTS

PEAK_AM, PEAK_PM = (7, 9), (16, 19)


def load() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / "obs_10min.parquet")


# ------------------------------------------------------------------ clustering of daily rhythms
def clusters(obs: pd.DataFrame, cams: pd.DataFrame) -> dict:
    wk = obs[~obs.weekend]
    prof = wk.pivot_table(index="camera_id", columns="hour", values="congestion4", aggfunc="mean").loc[:, 6:20]
    prof = prof.dropna()
    z = prof.sub(prof.mean(1), axis=0).div(prof.std(1) + 1e-9, axis=0)   # shape only
    best = None
    for k in range(2, 7):
        km = KMeans(k, n_init=20, random_state=0).fit(z)
        s = silhouette_score(z, km.labels_)
        if best is None or s > best[1]:
            best = (k, s, km)
    k, sil, km = best
    lab = pd.Series(km.labels_, index=z.index)
    cent = pd.DataFrame(km.cluster_centers_, columns=z.columns)
    names = {}
    for c in cent.index:
        day = cent.loc[c, 7:18]
        peak_h, peakiness = int(day.idxmax()), float(day.max() - day.median())
        names[c] = ("evening-peak" if peak_h >= 16 and peakiness > 0.8 else
                    "morning-peak" if peak_h <= 9 and peakiness > 0.8 else "all-day busy")
    dup = pd.Series(names).duplicated(keep=False)
    names = {c: (f"{n}-{c}" if dup[c] else n) for c, n in names.items()}
    out = pd.DataFrame({"camera_id": lab.index, "cluster": lab.values, "cluster_name": lab.map(names).values})
    out.to_parquet(PROCESSED / "camera_clusters.parquet", index=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    for c in cent.index:
        ax.plot(cent.columns, cent.loc[c], lw=2.5, label=f"{names[c]} (n={int((lab == c).sum())})")
    ax.set_xlabel("hour (weekdays)"); ax.set_ylabel("congestion (z-score within camera)")
    ax.set_title("Bangkok road types by daily traffic rhythm (k-means on 100 CCTV profiles)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGURES / "clusters_daily_profile.png", dpi=130); plt.close(fig)
    return dict(k=int(k), silhouette=round(float(sil), 3),
                sizes={names[c]: int((lab == c).sum()) for c in cent.index})


# ------------------------------------------------------------------ topic 1: rain effect
def _fe(formula: str, d: pd.DataFrame):
    return smf.ols(formula, data=d).fit(cov_type="cluster", cov_kwds={"groups": d["camera_id"]})


def rain_effect(obs: pd.DataFrame) -> dict:
    """FE-OLS: y ~ wet + camera FE + hour FE + date FE, SE clustered by camera.
    Headline y = congestion4 (cars/buses/trucks). Motorcycle results are reported but flagged: the audited val set
    shows the detector misses most motorcycles on wet frames (reports/label_audit_wet_dry.json)."""
    d = obs[obs.daylight.fillna(False) & obs.wet.notna()].copy()
    d["wet"] = d.wet.astype(int)
    d["om_rain"] = (d.rain_mm_15.fillna(0) >= 0.2).astype(int)
    d["log_veh"] = np.log1p(d.n_vehicles)
    d["moto_share"] = d.n_motorcycle / d.n_vehicles.replace(0, np.nan)
    d["peak"] = (d.hour.between(*PEAK_AM) | d.hour.between(*PEAK_PM)).astype(int)
    clu = pd.read_parquet(PROCESSED / "camera_clusters.parquet")
    d = d.merge(clu, on="camera_id", how="left")
    fe = "C(camera_id) + C(hour) + C(date)"

    def eff(y, g, x="wet"):
        m = _fe(f"{y} ~ {x} + {fe}", g)
        base = g[g[x] == 0][y].mean()
        return dict(coef=round(float(m.params[x]), 4), se=round(float(m.bse[x]), 4), p=round(float(m.pvalues[x]), 4),
                    pct_of_dry=round(100 * float(m.params[x]) / base, 1) if base else None, dry_mean=round(float(base), 3))

    res = {"n_obs": int(len(d)), "wet_share": round(float(d.wet.mean()), 4)}
    periods = {"all": d, "peak": d[d.peak == 1], "offpeak": d[d.peak == 0]}
    res["headline_congestion4"] = {k: eff("congestion4", g) for k, g in periods.items()}
    res["cars"] = {k: eff("n_car", g) for k, g in periods.items()}
    res["buses"] = eff("n_bus", d); res["trucks"] = eff("n_truck", d)
    res["robustness_openmeteo_rain"] = {k: eff("congestion4", g, "om_rain") for k, g in periods.items()}
    res["all_vehicles_congestion_idx"] = {k: eff("congestion_idx", g) for k, g in periods.items()}
    res["motorcycles_UNRELIABLE"] = dict(count=eff("n_motorcycle", d),
                                         share=eff("moto_share", d.dropna(subset=["moto_share"])),
                                         note="detector motorcycle recall 41% dry vs 9% wet on audited images -> do not interpret")
    by = {}
    for name, g in d.dropna(subset=["cluster_name"]).groupby("cluster_name"):
        by[name] = {k: eff("congestion4", gg) for k, gg in (("peak", g[g.peak == 1]), ("offpeak", g[g.peak == 0]))}
    res["by_cluster"] = by
    # does the detector get less confident on wet frames? (artefact check)
    det = pd.read_parquet(PROCESSED.parent / "interim" / "detections.parquet", columns=["camera_id", "slot", "cls_name", "conf"])
    det = det.merge(d[["camera_id", "slot", "wet"]], on=["camera_id", "slot"])
    res["detector_conf_wet_vs_dry"] = det.groupby(["cls_name", "wet"]).conf.mean().unstack().round(3).to_dict("index")
    return res


def event_study(obs: pd.DataFrame) -> dict:
    on = pd.read_parquet(PROCESSED / "onsets.parquet")
    d = obs[obs.daylight.fillna(False)].copy()
    dry = d[d.wet == False]
    base = dry.groupby(["camera_id", "hour"]).congestion4.mean().rename("base")
    d = d.join(base, on=["camera_id", "hour"]); d["dev"] = d.congestion4 - d.base
    d = d.set_index(["camera_id", "slot"]).sort_index()
    rows = []
    for r in on.itertuples():
        for k in range(-6, 13):
            t = r.onset + pd.Timedelta(minutes=10 * k)
            if (r.camera_id, t) in d.index:
                rows.append((k * 10, d.loc[(r.camera_id, t), "dev"]))
    es = pd.DataFrame(rows, columns=["min", "dev"]).groupby("min").dev.agg(["mean", "sem", "count"])
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.axvline(0, color="grey", ls="--"); ax.axhline(0, color="k", lw=.6)
    ax.errorbar(es.index, es["mean"], yerr=1.96 * es["sem"], marker="o", capsize=3)
    ax.set_xlabel("minutes from wet-road onset (camera-detected)"); ax.set_ylabel("4-wheel congestion vs same camera-hour, dry")
    ax.set_title(f"Event study: traffic around rain onset (n={len(on)} onsets)")
    fig.tight_layout(); fig.savefig(FIGURES / "event_study_rain_onset.png", dpi=130); plt.close(fig)
    es.to_csv(REPORTS / "event_study.csv")
    pre = es.loc[-60:-10, "mean"].mean(); post = es.loc[10:60, "mean"].mean(); late = es.loc[70:120, "mean"].mean()
    return dict(n_onsets=int(len(on)), mean_dev_pre=round(float(pre), 4), mean_dev_0_60=round(float(post), 4),
                mean_dev_70_120=round(float(late), 4))


def hourly_plot(obs: pd.DataFrame):
    d = obs[obs.daylight.fillna(False) & obs.wet.notna()]
    p = d.groupby(["hour", "wet"]).congestion4.mean().unstack()
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(p.index, p[False], label="dry road", lw=2); ax.plot(p.index, p[True], label="wet road", lw=2)
    ax.set_xlabel("hour"); ax.set_ylabel("4-wheel congestion index"); ax.legend(); ax.set_title("Cars/buses/trucks by hour: wet vs dry road (raw means)")
    fig.tight_layout(); fig.savefig(FIGURES / "congestion_hour_wet_vs_dry.png", dpi=130); plt.close(fig)


def run() -> dict:
    cams = pd.read_csv(CAMERA_CSV)
    obs = load()
    res = {"clusters": clusters(obs, cams)}
    res["rain_effect"] = rain_effect(obs)
    res["event_study"] = event_study(obs)
    hourly_plot(obs)
    res["weekday_vs_weekend_congestion4"] = obs.groupby("weekend").congestion4.mean().round(3).to_dict()
    (REPORTS / "findings_traffic.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))
    return res


if __name__ == "__main__":
    run()
