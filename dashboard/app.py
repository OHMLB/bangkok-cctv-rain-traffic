"""Streamlit BI dashboard (starter) — run:  .venv/bin/streamlit run dashboard/app.py

Pages: Overview map (time slider) · Rain sensor (topic 13) · Rain x traffic (topic 1) · Data quality
This is a working skeleton built on data/processed/*; polish (layout, Thai labels, colours) is a teammate TODO.
"""
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import pydeck as pdk
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
P, R, F = ROOT / "data" / "processed", ROOT / "reports", ROOT / "reports" / "figures"
st.set_page_config(page_title="Bangkok CCTV: Rain & Traffic", layout="wide")


@st.cache_data
def load():
    cams = pd.read_csv(ROOT / "data" / "raw" / "cctv_info.csv")
    obs = pd.read_parquet(P / "obs_10min.parquet")
    clu = pd.read_parquet(P / "camera_clusters.parquet") if (P / "camera_clusters.parquet").exists() else None
    jr = lambda n: json.loads((R / n).read_text()) if (R / n).exists() else {}
    return cams, obs, clu, jr("findings_rain.json"), jr("findings_traffic.json")


cams, obs, clu, fr, ft = load()
page = st.sidebar.radio("Page", ["Overview map", "Rain sensor (13)", "Rain × traffic (1)", "Data quality"])

if page == "Overview map":
    st.title("Bangkok traffic & rain from 100 CCTV cameras — 25–31 Aug 2026")
    slots = sorted(obs.slot.unique())
    t = st.select_slider("Time (10-min slot)", options=slots, value=slots[len(slots) // 2],
                         format_func=lambda x: pd.Timestamp(x).strftime("%a %d %b %H:%M"))
    layer = st.radio("Colour by", ["congestion_idx", "p_wet_s"], horizontal=True)
    d = obs[obs.slot == t].merge(cams[["camera_id", "latitude", "longitude", "location_en"]])
    d["v"] = d[layer].fillna(0).clip(0, 1)
    d["color"] = d.v.apply(lambda v: [int(255 * v), int(80 * (1 - v)), int(255 * (1 - v)), 200] if layer == "congestion_idx"
                           else [30, 90, int(120 + 135 * v), int(60 + 195 * v)])
    st.pydeck_chart(pdk.Deck(
        map_style=None, initial_view_state=pdk.ViewState(latitude=13.76, longitude=100.53, zoom=11.2),
        layers=[pdk.Layer("ScatterplotLayer", d, get_position="[longitude, latitude]", get_fill_color="color",
                          get_radius=320, pickable=True)],
        tooltip={"text": "{location_en}\nvehicles: {n_vehicles}\ncongestion: {congestion_idx}\np_wet: {p_wet_s}"}))
    c1, c2, c3 = st.columns(3)
    c1.metric("Cameras reporting", int(d.camera_id.nunique()))
    c2.metric("Mean congestion index", f"{d.congestion_idx.mean():.2f}")
    c3.metric("% cameras wet road", f"{100 * d.wet.fillna(False).mean():.0f}%")

elif page == "Rain sensor (13)":
    st.title("CCTV as a rain-sensor network")
    v = fr.get("validation", {})
    c1, c2, c3 = st.columns(3)
    c1.metric("Daily ranking vs Open-Meteo (Spearman)", f"{v.get('daily_spearman', 0):.2f}")
    c2.metric("Median minutes road stays wet", fr.get("drying", {}).get("median_wet_minutes_after_onset", "–"))
    c3.metric("Flood tickets/cam-day: wet vs dry", " vs ".join(f"{x:.2f}" for x in v.get("traffy_mean_tickets_wet_vs_dry_camdays", {}).values()))
    for f in ["rain_coverage_by_day.png"]:
        if (F / f).exists():
            st.image(str(F / f))
    gifs = sorted(F.glob("rain_map_*.gif"))
    if gifs:
        st.image(str(gifs[0]), caption="Animated wet-road map (IDW of 100 cameras)")
    st.json(fr.get("storm_motion", {}), expanded=False)

elif page == "Rain × traffic (1)":
    st.title("Rain makes rush hour denser and empties the off-peak")
    re_ = ft.get("rain_effect", {})
    h = re_.get("headline_congestion4", {})
    cars = re_.get("cars", {})
    fmt = lambda d: f"{d.get('pct_of_dry', 0):+.1f}%" if d else "–"
    sig = lambda d: f"p = {d.get('p', 1):.3f}" if d else ""
    c1, c2, c3 = st.columns(3)
    c1.metric("Rush hour: 4-wheel congestion (wet vs dry)", fmt(h.get("peak")), sig(h.get("peak")))
    c2.metric("Rush hour: cars in frame", fmt(cars.get("peak")), sig(cars.get("peak")))
    c3.metric("Off-peak: 4-wheel congestion", fmt(h.get("offpeak")), sig(h.get("offpeak")))
    st.caption("FE regression (camera + hour + date fixed effects, SE clustered by camera), daylight frames. "
               "Motorcycles excluded: detector recall drops on wet frames (see Data quality → label audit).")
    for f in ["congestion_hour_wet_vs_dry.png", "event_study_rain_onset.png", "clusters_daily_profile.png"]:
        if (F / f).exists():
            st.image(str(F / f))
    if re_.get("by_cluster"):
        st.subheader("Effect by road type")
        st.dataframe(pd.DataFrame({c: {p: f"{v['pct_of_dry']:+.1f}% (p={v['p']:.3f})" for p, v in x.items()}
                                   for c, x in re_["by_cluster"].items()}).T)
    if re_.get("robustness_openmeteo_rain"):
        st.subheader("Robustness: Open-Meteo rain instead of camera wetness")
        st.dataframe(pd.DataFrame(re_["robustness_openmeteo_rain"]).T[["pct_of_dry", "p"]])

else:
    st.title("Data quality")
    img = pd.read_parquet(ROOT / "data" / "interim" / "images.parquet")
    q = img[["is_blank", "is_frozen", "is_valid"]].sum().rename("images")
    st.bar_chart(q)
    st.plotly_chart(px.histogram(img.groupby("camera_id").is_valid.mean().rename("valid share"), nbins=30))
    st.write("Images per day:", img.groupby(img.ts.dt.date).size())
    st.subheader("Vehicle-label audit (200 held-out images, 20 cameras)")
    if (F / "label_audit.png").exists():
        st.image(str(F / "label_audit.png"))
    if (R / "label_audit_wet_dry.json").exists():
        st.write("Detector count ÷ audited count, wet vs dry frames:")
        st.dataframe(pd.DataFrame(json.loads((R / "label_audit_wet_dry.json").read_text())).drop(index="note", errors="ignore"))
