"""Shared pieces of the dashboard: paths, constants, styling, data loading and the header band."""
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
IMG_ROOT = Path(os.environ.get("CCTV_IMAGES", DATA / "images" / "cctv_images"))
DAYS = ["2026-08-31", "2026-08-25", "2026-08-26", "2026-08-27", "2026-08-28", "2026-08-29", "2026-08-30"]   # Monday first
DAY_TH = {"2026-08-25": "อ. 25", "2026-08-26": "พ. 26", "2026-08-27": "พฤ. 27", "2026-08-28": "ศ. 28",
          "2026-08-29": "ส. 29", "2026-08-30": "อา. 30", "2026-08-31": "จ. 31"}
TIMES = [f"{h:02d}:{m:02d}" for h in range(6, 22) for m in range(0, 60, 10) if (h, m) <= (21, 0)]
MIN_CAMS = 50                       # below this, a city-wide share is not shown
RAINY_DAY = 0.30                    # day gets a rain icon when peak wet share reaches this
FLOOD_WORDS = "น้ำท่วม|น้ำขัง|ท่วม|น้ำรอการระบาย"
BLUE = [37, 125, 224]                # rain: map area, card tags and chart shading share this hue
TAG_RAIN, TAG_CAR, TAG_INFO, TAG_WARN = "blue", "orange", "gray", "yellow"   # card tag colours, set in config.toml
TRAFFIC_LINE = "#f47230"             # traffic hue, same as the orange card tags
# cars, buses and trucks in frame vs the camera's own busiest level (congestion4, its p95 = 1.0); motorcycles not counted
TRAFFIC = [(0.5, "น้อย", [46, 158, 91]), (0.8, "ปานกลาง", [242, 169, 59]), (np.inf, "มาก", [214, 48, 49])]
FONT = "IBM Plex Sans Thai, sans-serif"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Thai:wght@400;500;600;700&display=swap');
html, body, [class*="st-"], .stMarkdown, .stMetric, button, input { font-family: 'IBM Plex Sans Thai', sans-serif; }
h1, h2, h3 { font-family: 'IBM Plex Sans Thai', sans-serif !important; font-weight: 700 !important; }
.block-container { padding: 0 4px 3rem; max-width: none; }   /* cards and map run almost edge to edge */
.block-container > [data-testid="stVerticalBlock"] { gap: 4px; }   /* 4px between page blocks, same as card gaps */
[data-testid="stElementContainer"]:has(> [data-testid="stMarkdown"] style) { display: none; }   /* style-only blocks take no gap */
[data-testid="stIconMaterial"] { font-family: 'Material Symbols Rounded' !important; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stHeader"], [data-testid="stHeader"] * { pointer-events: none; }   /* let clicks reach the header band */
[data-testid="stHeader"] button { pointer-events: auto; color: #fff; }
[data-testid="stMainMenu"] { display: none; }   /* no menu: header text sits 32px in on both sides */
/* header band: full-bleed dark background behind title + controls */
.st-key-hdr { background: #1d2733; box-shadow: 0 0 0 100vmax #1d2733; clip-path: inset(-100vmax -100vmax 0 -100vmax);
              padding: 23px 28px 22px; margin-bottom: 0; }   /* header text stays 32px in */
.st-key-hdr h2 { color: #fff; padding-top: 0; }
.st-key-hdr [data-testid="stHeaderActionElements"] { display: none; }   /* no anchor-link icon on the title */
.st-key-hdr .sub { color: #aab4c0; margin: -10px 0 6px; font-size: 14px; }
.st-key-hdr [data-testid="stWidgetLabel"] p { color: #c9d1da; }
.st-key-hdr button[data-variant="segmented_control"] { background: transparent !important; color: #dfe4ea !important;
              border-color: rgba(255,255,255,.28) !important; }
.st-key-hdr button[data-variant="segmented_control"]:hover { background: rgba(255,255,255,.10) !important; color: #fff !important; }
.st-key-hdr button[data-variant="segmented_control"][data-selected="true"] { background: #fff !important;
              color: #1b1f24 !important; border-color: #fff !important; font-weight: 600; }
/* page tabs under the subtitle */
.st-key-tabs { gap: 20px; margin-top: 2px; }
.st-key-tabs a { padding: 0 0 4px !important; border-radius: 0 !important; background: transparent !important;
                 border-bottom: 2px solid transparent; }
.st-key-tabs a p, .st-key-tabs a span { color: #aab4c0 !important; font-size: 14px; }
.st-key-tabs a:hover p, .st-key-tabs a:hover span { color: #fff !important; }
/* time slider on the dark band: invert the track (dark fill -> light), white thumb and value */
.st-key-when [data-testid="stSlider"] [role="group"] > div > div:first-child { background-color: #b5ada3; filter: invert(1); }
.st-key-when [data-testid="stSlider"] [role="group"] > div > div:nth-child(2) { background: #fff !important; }
.st-key-when [data-testid="stSliderThumbValue"] p { color: #fff; font-weight: 600; }
.st-key-when [data-testid="stSliderTickBar"] p { color: #8d99a6; }
.st-key-play button, .st-key-pause button { background: transparent !important; color: #fff !important;
              border: 1px solid rgba(255,255,255,.35) !important; width: 32px; min-height: 32px; height: 32px;
              padding: 0 !important; justify-content: center; border-radius: 4px !important; }   /* same height as day pills */
.st-key-play button:hover, .st-key-pause button:hover { background: rgba(255,255,255,.12) !important; }
.st-key-play button [data-testid="stIconMaterial"], .st-key-pause button [data-testid="stIconMaterial"] { font-size: 22px; }
.st-key-play button:disabled, .st-key-pause button:disabled { color: rgba(255,255,255,.28) !important;
              border-color: rgba(255,255,255,.14) !important; }
/* one corner radius everywhere: 4px (cards, map, controls, tags) */
.st-key-hdr button[data-variant="segmented_control"]:first-child { border-radius: 4px 0 0 4px !important; }
.st-key-hdr button[data-variant="segmented_control"]:last-child { border-radius: 0 4px 4px 0 !important; }
[data-testid="stMetricDelta"] { border-radius: 4px !important; }
[data-testid="stMetric"] { background: #fff; border-radius: 4px !important; border-color: #e4e7eb !important; }
[data-testid="stDeckGlJsonChart"] > div:last-child { border: 1px solid #e4e7eb; border-radius: 4px;
              overflow: hidden; }   /* same frame as the cards */
[data-testid="stDeckGlJsonChart"] [data-testid="stElementToolbar"] { top: 8px !important; right: 52px !important;
              z-index: 2; }   /* fullscreen button inside the map, next to zoom, not over the cards */
/* compact card: label on top, value and tag side by side */
[data-testid="stMetric"] > div { display: grid; grid-template-columns: auto 1fr; align-items: center;
              column-gap: 12px; padding: 10px 16px 12px; }
[data-testid="stMetric"] > div > label { grid-column: 1 / -1; }
[data-testid="stMetricValue"] { font-size: 1.75rem; line-height: 1.4; padding-bottom: 0; }
[data-testid="stMetricValue"] + div { padding: 0; }
.legend { display: flex; flex-wrap: wrap; gap: 18px; font-size: 13px; color: #59626e; margin: 2px 0 0; }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.dot { width: 12px; height: 12px; border-radius: 50%; display: inline-block; }
.swatch { width: 20px; height: 12px; border-radius: 2px; display: inline-block; }
.line { width: 18px; height: 2px; display: inline-block; }
.line.dash { background: repeating-linear-gradient(90deg, #9aa3ad 0 3px, transparent 3px 6px); }
.diamond { width: 9px; height: 9px; background: #1559a8; transform: rotate(45deg); display: inline-block; outline: 1.5px solid #fff; }
/* white boxes for charts and notes, same frame as the cards */
[class*="st-key-box"] { background: #fff; border: 1px solid #e4e7eb; border-radius: 4px; padding: 14px 16px 10px; gap: 4px; }
[class*="st-key-box"] [data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }
.box-title { font-size: 16px; font-weight: 600; }
.box-sub { font-size: 13px; color: #59626e; }
/* place search drop-down: 32px tall instead of Streamlit's 40px */
[class*="st-key-q_"] [data-testid="stSelectbox"] > div > div { height: 32px; min-height: 32px; }
[class*="st-key-q_"] [data-testid="stSelectbox"] > div > div > div { height: 30px; }
[class*="st-key-q_"] [data-testid="stSelectbox"] :is(input, button) { height: 30px; padding-top: 0 !important;
              padding-bottom: 0 !important; }
</style>
"""


def style():
    st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------- data
def _clean(s: str) -> str:
    s = re.sub(r"^[A-Z0-9]+(-[A-Z0-9]+)+-", "", str(s))          # drop device codes such as TF-KS-01-
    return re.sub(r"\s+", " ", s.replace("-", " ")).strip()


def _norm(s: str) -> str:
    """Text for the place search: lower case, no spaces, dashes or dots, so "รัชดา ลาดพร้าว" finds "รัชดา-ลาดพร้าว"."""
    return re.sub(r"[\s\-_.,()]+", "", str(s)).lower()


def place_search(key: str, cams: pd.DataFrame) -> set | None:
    """Place search as a drop-down of every camera in camera-number order, which the user can also type into: typing
    narrows the list, picking one shows that camera, and typed text kept with Enter shows every camera whose Thai or
    English name, road or number contains it. Returns the camera ids to show, or None while the box is empty. The
    choice stays when the user switches page and back."""
    c = cams.set_index("camera_id").sort_index()
    label = {int(i): f"{i} · {n}" + (f" · {r}" if isinstance(r, str) and r not in n else "")
             for i, n, r in zip(c.index, c.name, c.road_name)}
    v = st.selectbox("ค้นหาสถานที่", list(label), index=None, format_func=lambda x: label.get(x, str(x)), key=key,
                     placeholder="ค้นหาสถานที่หรือเลขกล้อง", icon=":material/search:",
                     accept_new_options=True, filter_mode="contains", persist_state="session",
                     label_visibility="collapsed")
    if v is None:
        return None
    if not isinstance(v, str):
        return {int(v)}
    q = _norm(v)
    return set(cams.camera_id[cams.search.str.contains(q, regex=False)]) if q else None


@st.cache_data
def load():
    cams = pd.read_csv(DATA / "raw" / "cctv_info.csv").drop(columns=["ip_address"])
    cams = cams.merge(pd.read_parquet(DATA / "external" / "osm_roads.parquet")[["camera_id", "road_name"]],
                      on="camera_id", how="left")
    cams["name"] = cams.location.map(_clean)
    detail = cams.location_detail.map(_clean).str.replace("รถมาจาก", "จาก", regex=False)
    detail = pd.Series([d[len(n):].strip() if d.startswith(n) else d for n, d in zip(cams.name, detail)],
                       index=cams.index)                       # drop the place name when the detail repeats it
    dup = cams.name.duplicated(keep=False) & (detail != "")
    cams.loc[dup, "name"] = cams.loc[dup, "name"] + " · " + detail[dup]
    cams.loc[cams.name.duplicated(keep=False), "name"] += " (" + cams.camera_id.astype(str) + ")"
    cams["search"] = cams[["name", "location", "location_detail", "location_en", "location_detail_en", "road_name"]].fillna(
        "").astype(str).agg(" ".join, axis=1).map(_norm) + "|" + cams.camera_id.astype(str)    # what the place search looks in

    obs = pd.read_parquet(DATA / "processed" / "obs_10min.parquet")
    obs["day"] = obs.slot.dt.strftime("%Y-%m-%d")
    obs["time"] = obs.slot.dt.strftime("%H:%M")
    obs["wet"] = obs.wet.astype("boolean")
    im = pd.read_parquet(DATA / "interim" / "images.parquet", columns=["camera_id", "ts", "slot", "path", "is_valid", "is_dup_slot"])
    im = im[im.is_valid & ~im.is_dup_slot]
    im["file"] = im.camera_id.astype(str) + "/" + im.path.str.split("/").str[-1]     # <camera_id>/<file name>
    obs = obs.merge(im[["camera_id", "slot", "ts", "file"]], on=["camera_id", "slot"], how="left")
    # "normal" = same camera, same hour, same day type, road not wet
    base = obs[obs.wet.fillna(False) == False].groupby(["camera_id", "hour", "weekend"]).congestion4.mean()
    obs = obs.join(base.rename("cong_norm"), on=["camera_id", "hour", "weekend"])

    drying = pd.read_parquet(DATA / "processed" / "drying.parquet").assign(day=lambda d: d.date.astype(str))
    tr = pd.read_parquet(DATA / "external" / "traffy.parquet")
    tr = tr[tr.description.fillna("").str.contains(FLOOD_WORDS, regex=True)].assign(
        day=lambda d: d.ts.dt.strftime("%Y-%m-%d"), time=lambda d: d.ts.dt.strftime("%H:%M"))

    slot = obs.groupby(["day", "time"]).agg(n=("camera_id", "nunique"), wet=("wet", "mean"))
    rainy = set(slot[slot.n >= MIN_CAMS].groupby("day").wet.max().loc[lambda s: s >= RAINY_DAY].index)
    return cams, obs, drying, tr, rainy


# ---------------------------------------------------------------- header band
def header(sub: str, active: int):
    """Dark band with title, subtitle and page tabs on the left (tab number `active` underlined).
    Returns the right-hand column for page controls."""
    st.markdown(f"""<style>
.st-key-tabs > div:nth-child({active}) a {{ border-bottom-color: #fff; }}
.st-key-tabs > div:nth-child({active}) a p {{ color: #fff !important; font-weight: 600; }}
</style>""", unsafe_allow_html=True)
    with st.container(key="hdr"):
        left, right = st.columns([1, 1], vertical_alignment="top")
        with left:
            st.markdown("## ฝน × รถ กรุงเทพฯ")
            st.markdown(f'<div class="sub">{sub}</div>', unsafe_allow_html=True)
            with st.container(horizontal=True, key="tabs"):
                st.page_link("page_day.py", label="สถานการณ์รายวัน")
                st.page_link("page_week.py", label="ฝนกับรถทั้งสัปดาห์")
    return right
