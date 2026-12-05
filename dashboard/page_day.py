"""Day page: pick a day and a time, see where it rains, how busy each road is, and the photo from one camera."""
import base64
import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st
from PIL import Image, ImageDraw

import basemaps
from common import (BLUE, DAY_TH, DAYS, FONT, IMG_ROOT, MIN_CAMS, TAG_CAR, TAG_INFO, TAG_RAIN, TIMES, TRAFFIC,
                    TRAFFIC_LINE, header, load, place_search)

PLAY_STEP = 1.0                     # seconds per 10-minute step when playing
DEFAULT_CAM = 599                   # camera shown in the side panel before any click
MAP_MIN_H = 480                     # map + panel fill the window down to its bottom edge, but never get shorter than this
CHART_MIN_H = 90                    # day chart in the side panel grows into any spare height, down to this
PHOTO_MIN_H = 160                   # on a short window the photo shrinks (whole frame kept) before the panel scrolls
# rain layer colours, Windy-like: share of nearby cameras that see a wet road -> blue (a few) through green and
# yellow to red and magenta (all of them). Below RAIN_MIN_SHARE no rain is drawn.
RAIN_STOPS = [(0.10, (66, 103, 214)), (0.25, (42, 160, 214)), (0.40, (40, 190, 160)), (0.55, (110, 200, 70)),
              (0.70, (232, 214, 58)), (0.85, (236, 110, 48)), (1.00, (205, 50, 160))]
RAIN_MIN_SHARE = RAIN_STOPS[0][0]
RAIN_ALPHA = 0.62
BASEMAPS = {"map": ("แผนที่", basemaps.TOPO), "satellite": ("ดาวเทียม", basemaps.SATELLITE)}   # button -> (label, style)
RANK_ROW_H = 36                   # px per camera in the ranking on the left (it scrolls inside its own box)
RANK_NAME_LEN = 42                  # camera names in the ranking are cut to this many characters
FULL_CAMS = 90                      # below this many cameras with a photo, a note appears on the map
RAIN_SIGMA_KM = 0.8                 # how far one camera's wet/dry reading spreads on the rain layer
RAIN_GRID = 0.003                   # rain layer cell size in degrees (about 330 m)
NO_IMAGE = [195, 201, 208]
SEL_RING = (29, 39, 51)              # same ink as the header band
FLOOD_MARK = (21, 89, 168)           # Traffy flood reports: dark blue diamond
ICON = 64                           # icon cell size in the atlas (px)
I_NONE, I_RING, I_FLOOD = len(TRAFFIC), len(TRAFFIC) + 1, len(TRAFFIC) + 2

st.markdown("""
<style>
/* the page is exactly one window tall: the map row takes whatever height the header and cards leave, so it grows
   in full screen (F11) and shrinks back without a scrollbar */
.block-container { height: 100dvh; padding-bottom: 4px !important; display: flex; flex-direction: column; }
.block-container > [data-testid="stVerticalBlock"] { flex: 1 1 0; min-height: 0; }
[data-testid="stLayoutWrapper"]:has(.st-key-panel) { flex: 1 1 0; min-height: MAP_MIN_Hpx; }
[data-testid="stHorizontalBlock"]:has(.st-key-panel) { height: 100%; }
[data-testid="stColumn"]:has(.st-key-panel) { flex: 0 0 420px !important; width: 420px !important; }
[data-testid="stColumn"]:has(.st-key-box_rank) { flex: 0 0 340px !important; width: 340px !important; }
@media (max-width: 1500px) { [data-testid="stColumn"]:has(.st-key-box_rank) { flex-basis: 290px !important; width: 290px !important; } }
[data-testid="stColumn"]:has([data-testid="stDeckGlJsonChart"]) { flex: 1 1 0 !important; width: auto !important; min-width: 0;
              position: relative; container-type: inline-size; }
/* ranking: box as tall as the map, the bars scroll inside it */
.st-key-box_rank { height: 100%; min-height: 0; padding-right: 6px; }
.st-key-box_rank > :has(.st-key-rank_scroll) { flex: 1 1 0; min-height: 0; display: flex; flex-direction: column; }
.st-key-rank_scroll { flex: 1 1 0; min-height: 0; overflow-y: auto; scrollbar-width: thin; padding-right: 6px; }
/* note over the top-left of the map when many cameras have no photo (no layout shift while playing) */
[data-testid="stElementContainer"]:has(.gapnote) { position: absolute; top: 48px; left: 10px; z-index: 3; width: auto !important; }
/* map switches over the top-left of the map: basemap (map / satellite) and rain on/off, drawn like map controls */
[data-testid="stLayoutWrapper"]:has(> .st-key-mapctl) { position: absolute; top: 10px; left: 10px; z-index: 3;
              width: auto !important; }
.st-key-mapctl { gap: 8px; align-items: center; }
.st-key-mapctl [data-testid="stButtonGroup"] { box-shadow: 0 1px 3px rgba(0,0,0,.15); border-radius: 4px; }
.st-key-mapctl button[data-variant="segmented_control"] { height: 29px; min-height: 29px; padding: 0 12px !important;
              background: #fff !important; color: #3d4652 !important; border-color: #d5dae0 !important; }
.st-key-mapctl button[data-variant="segmented_control"] p { font-size: 13px; }
.st-key-mapctl button[data-variant="segmented_control"]:hover { background: #f1f3f5 !important; }
.st-key-mapctl button[data-variant="segmented_control"][data-selected="true"] { background: #1d2733 !important;
              color: #fff !important; border-color: #1d2733 !important; }
.st-key-mapctl button[data-variant="segmented_control"]:first-child { border-radius: 4px 0 0 4px !important; }
.st-key-mapctl button[data-variant="segmented_control"]:last-child { border-radius: 0 4px 4px 0 !important; }
.st-key-rain_on { background: #fff; border-radius: 4px; box-shadow: 0 1px 3px rgba(0,0,0,.15); padding: 0 10px 0 8px;
              height: 29px; display: flex; align-items: center; width: auto !important; }
.st-key-rain_on label p { font-size: 13px; color: #3d4652; }
.gapnote { background: #fff3d1; color: #8a5a00; border-radius: 4px; padding: 4px 10px; font-size: 13px;
           box-shadow: 0 1px 2px rgba(0,0,0,.12); }
/* centre button under the map's zoom buttons, drawn like them (29 px, same grey, same ring) */
.st-key-recenter_btn { position: absolute; top: 81px; right: 14px; z-index: 3; width: auto !important; }
.st-key-recenter_btn button { width: 29px; height: 29px; min-height: 29px; padding: 0 !important; border: 0 !important;
              border-radius: 4px !important; background: #f4f5f7 !important; box-shadow: 0 0 0 2px rgba(0,0,0,.1);
              color: #333 !important; justify-content: center; }
.st-key-recenter_btn button:hover { background: #e8eaed !important; }
.st-key-recenter_btn [data-testid="stIconMaterial"] { font-size: 18px; }
/* legend inside the map, bottom-left, one line; it wraps only when the map is narrow, and stops short of the
   map credits on the right. Clicks pass through to the map. */
[data-testid="stElementContainer"]:has(.map-legend) { position: absolute; bottom: 10px; left: 10px; z-index: 3;
              width: auto !important; max-width: calc(100% - 270px); pointer-events: none; }
[data-testid="stElementContainer"]:has(.map-legend) [data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }
.map-legend { background: rgba(255,255,255,.94); border-radius: 4px; padding: 6px 12px; box-shadow: 0 1px 3px rgba(0,0,0,.15);
              display: flex; flex-wrap: wrap; align-items: center; column-gap: 20px; row-gap: 4px; font-size: 13px; color: #3d4652; }
.map-legend > div { display: flex; flex-wrap: wrap; align-items: center; gap: 12px; }
.map-legend .rainbar { display: inline-flex; width: 245px; height: 17px; border-radius: 3px; }
.map-legend .rainbar b { flex: 1; text-align: center; font-size: 11px; line-height: 17px; font-weight: 600; color: #1d2733; }
.map-legend span { display: inline-flex; align-items: center; gap: 6px; }
/* map 640 px wide or less (a 1366 px screen): the map credits fold into a small (i) button, so the legend can run
   almost the full width and stays on 2 lines */
@container (max-width: 640px) {
  [data-testid="stElementContainer"]:has(.map-legend) { max-width: calc(100% - 54px); }
  .map-legend { column-gap: 14px; }
  .map-legend > div { gap: 10px; }
}
/* side panel: selected camera */
.st-key-panel { background: #fff; border: 1px solid #e4e7eb; border-radius: 4px; padding: 12px 16px; gap: 6px;
                height: 100%; min-height: 0; overflow-y: auto; }   /* same height as the map; scrolls only on a very short window */
.st-key-panel [data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }
.st-key-panel img { border-radius: 4px; display: block; }
/* photo (or its placeholder) gives up height first when the window is short */
.st-key-panel > [data-testid="stElementContainer"]:has([data-testid="stImage"], .p-noimg) { flex: 0 1 auto; min-height: PHOTO_MIN_Hpx; }
.st-key-panel > [data-testid="stElementContainer"]:has([data-testid="stImage"], .p-noimg) :is([data-testid="stFullScreenFrame"],
  [data-testid="stFullScreenFrame"] > div:has([data-testid="stImage"]), [data-testid="stImage"], [data-testid="stImageContainer"], img,
  [data-testid="stMarkdown"], [data-testid="stMarkdownContainer"], .p-noimg) { height: 100%; min-height: 0; }
.st-key-panel [data-testid="stImage"] img { width: 100%; object-fit: contain; }
/* the day chart at the bottom of the panel takes the spare height */
.st-key-panel > :has(.st-key-pchart) { flex: 1 1 0; display: flex; flex-direction: column; }
.st-key-pchart { gap: 4px; flex: 1 1 0; }
.st-key-daychart { flex: 1 1 0 !important; min-height: CHART_MIN_Hpx; }
.p-id { font-size: 13px; color: #59626e; }
.p-name { font-size: 18px; font-weight: 700; line-height: 1.4;
          display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }
.p-road { font-size: 14px; color: #3d4652; }
.p-noimg { aspect-ratio: 352 / 288; display: flex; align-items: center; justify-content: center; text-align: center;
           background: repeating-linear-gradient(45deg, #f4f5f7 0 8px, #eceef1 8px 16px); border-radius: 4px; color: #59626e; font-size: 14px; }
.p-rows { display: grid; grid-template-columns: 72px 1fr; row-gap: 4px; font-size: 14px; align-items: center; }
.p-rows > span:nth-child(odd) { color: #59626e; font-size: 13px; }
.p-rows > span:nth-child(even) { display: inline-flex; align-items: center; gap: 6px; color: #3d4652; }
.p-rows b { font-weight: 600; color: #1b1f24; }
.p-legend { font-size: 12px; gap: 12px; margin: 4px 0 0; }
</style>
""".replace("MAP_MIN_H", str(MAP_MIN_H)).replace("CHART_MIN_H", str(CHART_MIN_H)).replace("PHOTO_MIN_H", str(PHOTO_MIN_H)),
            unsafe_allow_html=True)

cams, obs, drying, traffy, rainy = load()
st.session_state.playing = st.session_state.get("playing", False)


# ---------------------------------------------------------------- play / pause
def _play():
    if st.session_state.t == TIMES[-1]:      # at the end of the day: start again from the morning
        st.session_state.t = TIMES[0]
    st.session_state.playing = True


def _pause():
    st.session_state.playing = False


# day and time survive a visit to the other page (Streamlit drops widget values of a page that is not shown)
st.session_state.setdefault("day", st.session_state.get("keep_day", "2026-08-29"))
st.session_state.setdefault("t", st.session_state.get("keep_t", "17:20"))
if "t_next" in st.session_state:             # step requested by the ticker, applied before the slider is built
    st.session_state.t = st.session_state.pop("t_next")

# ---------------------------------------------------------------- header + controls
right = header("กล้อง CCTV 100 ตัว ใช้วัดทั้งฝน (ถนนเปียก) และรถยนต์ในภาพ · 25–31 ส.ค. 2026 · ภาพทุก 10 นาที", active=1)
with right.container(key="when"):              # day + time filters, same width
    day = st.segmented_control("วัน", DAYS, required=True, key="day", label_visibility="collapsed",
                               format_func=lambda x: (":material/rainy: " if x in rainy else "") + DAY_TH[x], width="stretch")
    playing = st.session_state.playing
    with st.container(horizontal=True, vertical_alignment="bottom", gap="small", key="player"):
        st.button("", icon=":material/play_arrow:", key="play", help="เล่น: เลื่อนเวลาไปทีละ 10 นาที",
                  on_click=_play, disabled=playing)
        st.button("", icon=":material/pause:", key="pause", help="หยุด", on_click=_pause, disabled=not playing)
        t = st.select_slider("เวลา", TIMES, key="t", label_visibility="collapsed")
st.session_state.keep_day, st.session_state.keep_t = day, t

d = obs[obs.day == day]
s = d[d.time == t].merge(cams[["camera_id", "name", "latitude", "longitude"]], on="camera_id")   # cameras at the chosen time
n = s.camera_id.nunique()
WET_FROM, WET_TO = obs.time[obs.wet.notna()].min(), obs.time[obs.wet.notna()].max()   # wet model: daylight slots only
in_window = WET_FROM <= t <= WET_TO

# ---------------------------------------------------------------- 4 cards: 2 at the chosen time, 2 for the whole day
k = st.columns(4, gap="xxsmall")
help_wet = "% ของกล้องที่เห็นถนนเปียกในช่วง 10 นาทีนี้ โมเดลถนนเปียก/แห้งใช้เฉพาะภาพกลางวัน 06:30–18:15"
help_car = ("รถยนต์ในภาพ (รถเก๋ง/กระบะ + 2.5×บัส + 2×บรรทุก) เฉลี่ยทุกกล้อง เทียบกับกล้องเดียวกัน ชั่วโมงเดียวกัน "
            "ประเภทวันเดียวกัน ตอนถนนแห้ง (กล้องที่ไม่มีช่วงถนนแห้งให้เทียบจะไม่นับ) "
            "ไม่นับมอเตอร์ไซค์ เพราะโมเดลนับมอเตอร์ไซค์ได้ไม่ครบ")
if n >= MIN_CAMS and in_window:
    k[0].metric(f"ถนนเปียก ณ {t} น.", f"{100 * s.wet.mean():.0f}%", delta=f"{int(s.wet.sum())} จาก {int(s.wet.notna().sum())} กล้อง",
                delta_color=TAG_RAIN, delta_arrow="off", border=True, help=help_wet)
else:
    k[0].metric(f"ถนนเปียก ณ {t} น.", "–",
                delta="นอกช่วง 06:30–18:15" if not in_window else ("ไม่มีภาพช่วงนี้" if n == 0 else "กล้องรายงานน้อย"),
                delta_color=TAG_INFO, delta_arrow="off", border=True, help=help_wet)
paired = s.dropna(subset=["congestion4", "cong_norm"])      # cameras that have a dry "normal" at this hour
if len(paired) >= MIN_CAMS:
    diff = round(100 * (paired.congestion4.mean() / paired.cong_norm.mean() - 1))
    k[1].metric(f"รถยนต์ ณ {t} น. เทียบปกติ", f"{diff:+d}%" if diff else "0%",
                delta="มากกว่าปกติ" if diff > 0 else ("น้อยกว่าปกติ" if diff < 0 else "เท่ากับปกติ"), delta_color=TAG_CAR,
                delta_arrow="up" if diff > 0 else ("down" if diff < 0 else "off"), border=True, help=help_car)
else:
    k[1].metric(f"รถยนต์ ณ {t} น. เทียบปกติ", "–", delta="ไม่มีภาพช่วงนี้" if n == 0 else "กล้องรายงานน้อย",
                delta_color=TAG_INFO, delta_arrow="off",
                border=True, help=help_car)
by_slot = d.groupby("time").agg(n=("camera_id", "nunique"), wet=("wet", "mean"))
peak = by_slot.wet[by_slot.n >= MIN_CAMS].dropna()
k[2].metric("ฝนกว้างที่สุดของวัน", f"{100 * peak.max():.0f}%" if len(peak) else "–",
            delta=f"เวลา {peak.idxmax()} น." if len(peak) else None, delta_color=TAG_RAIN, delta_arrow="off", border=True,
            help="% ของกล้องที่เห็นถนนเปียกพร้อมกัน ในช่วง 10 นาทีที่สูงที่สุดของวัน")
flood = traffy[traffy.day == day]
k[3].metric("ร้องเรียนน้ำท่วมวันนี้", f"{len(flood)} เรื่อง", delta="Traffy Fondue", delta_color=TAG_INFO, delta_arrow="off",
            border=True, help="เรื่องใน Traffy Fondue ทั้งกรุงเทพฯ ที่ข้อความมีคำว่า น้ำท่วม/น้ำขัง/น้ำรอการระบาย "
                              "บนแผนที่แสดงเฉพาะเรื่องที่แจ้งถึงเวลาที่เลือก")


# ---------------------------------------------------------------- map layers
@st.cache_data
def icon_atlas() -> tuple[str, dict]:
    """Map marks drawn as icons: one circle per traffic state, a small grey one for 'no image', the dark ring
    for the selected camera and a diamond for flood reports. Pre-coloured icons keep their colours when a dot
    is selected (Streamlit greys out the fill colour of every unselected object)."""
    big = 4 * ICON
    white = (255, 255, 255)
    cells = [(c, 1.0, white) for _, _, c in TRAFFIC] + [(NO_IMAGE, 0.5, white), (None, 1.0, SEL_RING), ("flood", 0.62, white)]
    atlas = Image.new("RGBA", (ICON * len(cells), ICON))
    for i, (col, size, edge) in enumerate(cells):
        im = Image.new("RGBA", (big, big))
        dr = ImageDraw.Draw(im)
        c0, r = big / 2, big / 2 * size - 4
        if col == "flood":
            w = r * 0.22
            dr.polygon([(c0, c0 - r), (c0 + r, c0), (c0, c0 + r), (c0 - r, c0)], fill=white + (255,))
            dr.polygon([(c0, c0 - r + w), (c0 + r - w, c0), (c0, c0 + r - w), (c0 - r + w, c0)], fill=FLOOD_MARK + (255,))
        else:
            w = 2 * r * (0.075 if col else 0.085)               # edge width as a share of the diameter
            dr.ellipse([c0 - r, c0 - r, c0 + r, c0 + r], fill=edge + (255,))
            dr.ellipse([c0 - r + w, c0 - r + w, c0 + r - w, c0 + r - w], fill=tuple(col) + (255,) if col else (0, 0, 0, 0))
        atlas.paste(im.resize((ICON, ICON), Image.LANCZOS), (i * ICON, 0))
    buf = io.BytesIO()
    atlas.save(buf, "PNG")
    mapping = {str(i): {"x": i * ICON, "y": 0, "width": ICON, "height": ICON, "anchorY": ICON // 2, "mask": False}
               for i in range(len(cells))}
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(), mapping


def traffic_level(c4: float) -> int:
    return int(np.digitize(c4, [lim for lim, _, _ in TRAFFIC[:-1]]))


def dots(x: pd.DataFrame) -> pd.DataFrame:
    """All 100 cameras in a fixed order (so a selected index always means the same camera)."""
    x = x.copy()
    lvl = [traffic_level(v) for v in x.congestion4.fillna(0)]
    x["icon"] = [str(i) for i in lvl]
    r = (100 * (x.congestion4 / x.cong_norm.replace(0, np.nan) - 1)).round()
    x["l1"] = [f"รถยนต์: {TRAFFIC[i][1]} (เทียบปกติ {'–' if pd.isna(v) else f'{int(v):+d}%'})" for i, v in zip(lvl, r)]
    x["l2"] = "ถนน: " + pd.Series(np.where(x.wet.isna(), "ไม่มีข้อมูล (นอกช่วง 06:30–18:15)",
                                           np.where(x.wet.fillna(False).astype(bool), "เปียก", "แห้ง")), index=x.index)
    x = cams[["camera_id", "name", "latitude", "longitude"]].sort_values("camera_id").merge(
        x[["camera_id", "icon", "l1", "l2"]], on="camera_id", how="left")
    return x.fillna({"icon": str(I_NONE), "l1": "ไม่มีภาพในช่วงนี้ (ภาพเสียหรือภาพค้าง)", "l2": ""})


def flood_marks(f: pd.DataFrame) -> pd.DataFrame:
    """Flood reports filed up to the chosen time. Only the district is shown, not the street address."""
    f = f[f.time <= t]
    district = f.address.fillna("").str.extract(r"(เขต\s?\S+)", expand=False).fillna("")
    return pd.DataFrame({"latitude": f.lat, "longitude": f.lon, "icon": str(I_FLOOD),
                         "name": "ร้องเรียนน้ำท่วม/น้ำขัง (Traffy Fondue)",
                         "l1": "แจ้งเวลา " + f.time + " น.", "l2": district})


def rain_layer(s: pd.DataFrame):
    """Rain estimated from the cameras: kernel-weighted share of nearby cameras that see a wet road, coloured on the
    RAIN_STOPS scale (blue at 10%, magenta at 100%). It fades out where no camera is close. Returns None when nothing
    is wet or it is outside daylight."""
    w = s.dropna(subset=["wet"])
    if w.empty or not w.wet.any():
        return None
    lat0, lat1 = cams.latitude.min() - 0.04, cams.latitude.max() + 0.04
    lon0, lon1 = cams.longitude.min() - 0.04, cams.longitude.max() + 0.04
    lats = np.arange(lat1, lat0, -RAIN_GRID, dtype=np.float32)          # north first: image row 0 is the top
    lons = np.arange(lon0, lon1, RAIN_GRID, dtype=np.float32)
    dy = (lats[:, None, None] - w.latitude.values.astype(np.float32)) * 110.6
    dx = (lons[None, :, None] - w.longitude.values.astype(np.float32)) * 107.6
    kern = np.exp(-(dx ** 2 + dy ** 2) / (2 * RAIN_SIGMA_KM ** 2))
    support = kern.sum(-1)
    share = (kern * w.wet.astype(float).values.astype(np.float32)).sum(-1) / np.maximum(support, 1e-6)
    img = np.zeros((len(lats), len(lons), 4), np.uint8)
    for c in range(3):
        img[..., c] = np.interp(share, [x for x, _ in RAIN_STOPS], [rgb[c] for _, rgb in RAIN_STOPS])
    edge = np.clip((share - RAIN_MIN_SHARE) / 0.05, 0, 1)            # soft edge from 10% to 15% instead of a hard line
    img[..., 3] = (255 * RAIN_ALPHA * edge * np.clip(support / 0.5, 0, 1)).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img, "RGBA").save(buf, "PNG")
    uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    return pdk.Layer("BitmapLayer", None, image=pdk.types.String(uri), bounds=[float(lon0), float(lats[-1]), float(lons[-1]), float(lat1)])


def _pick_on_map():
    """A dot clicked on the map becomes the panel's camera. A click on empty map or on a flood report keeps it."""
    try:
        objs = st.session_state["map"]["selection"]["objects"]
    except (KeyError, TypeError):
        return
    if objs.get("cams"):
        st.session_state.cam = int(objs["cams"][0]["camera_id"])


def _pick_in_ranking(key: str):
    """A bar clicked in the ranking becomes the panel's camera."""
    try:
        pts = st.session_state[key]["selection"]["points"]
    except (KeyError, TypeError):
        return
    if pts:
        st.session_state.cam = int(pts[0]["customdata"][0])


def selected_camera() -> int:
    """Camera for the side panel: the last one clicked, on the map or in the ranking. Kept when the day or time changes."""
    st.session_state.setdefault("cam", DEFAULT_CAM)
    return st.session_state.cam


# ---------------------------------------------------------------- ranking (left)
def short(name: str, n: int = RANK_NAME_LEN) -> str:
    return name if len(name) <= n else name[:n - 1] + "…"


def ranked(s: pd.DataFrame, ids: set | None) -> pd.DataFrame:
    """Cameras with a photo at the chosen time, busiest first, with their place among all of them; only those in
    `ids` when a place search is on."""
    r = s.dropna(subset=["congestion4"]).sort_values("congestion4", ascending=False).reset_index(drop=True)
    r["rank"] = np.arange(1, len(r) + 1)
    return r if ids is None else r[r.camera_id.isin(ids)].reset_index(drop=True)


def rank_chart(r: pd.DataFrame, cam: int) -> go.Figure:
    """The ranking: car traffic in frame vs the camera's own busiest level, in the same colours as the map dots.
    Two lines per camera (name, then its bar) so names are readable in a narrow column. The selected camera's row
    is shaded and its name is bold."""
    y = np.arange(len(r))
    x = 100 * r.congestion4
    on = (r.camera_id == cam).values
    names = [f"<b>{k}. {short(nm)}</b>" if sel else f"{k}. {short(nm)}" for k, nm, sel in zip(r["rank"], r.name, on)]
    data = np.c_[r.camera_id, r.name, x.round()]
    hover = "กล้อง %{customdata[0]} · คลิกเพื่อดูภาพ<extra></extra>"     # short: a long label is cut off by the column
    fig = go.Figure()
    for i in np.flatnonzero(on):
        fig.add_hrect(y0=i - 0.5, y1=i + 0.5, fillcolor="#eef3fb", line_width=0, layer="below")
    fig.add_bar(x=x, y=y + 0.2, orientation="h", width=0.34, customdata=data, hovertemplate=hover,
                marker=dict(color=[f"rgb({c[0]},{c[1]},{c[2]})" for c in (TRAFFIC[traffic_level(v)][2] for v in r.congestion4)]),
                selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)),   # a click must not fade the others
                text=[f"{v:.0f}%" for v in x], textposition="outside", constraintext="none", cliponaxis=False,
                textfont=dict(size=11, color="#3d4652"))
    fig.add_scatter(x=np.zeros(len(r)), y=y - 0.18, mode="text", text=names, textposition="middle right", customdata=data,
                    hovertemplate=hover, textfont=dict(size=12, color="#1b1f24"),
                    selected=dict(textfont=dict(color="#1b1f24")), unselected=dict(textfont=dict(color="#1b1f24")))
    top = max(100.0, 100 * float(d.congestion4.max()))       # one scale for the whole day, so bars move but the axis does not
    fig.update_layout(height=len(r) * RANK_ROW_H + 4, margin=dict(l=0, r=0, t=2, b=2), showlegend=False, dragmode=False,
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font=dict(family=FONT, size=12, color="#3d4652"),
                      hoverlabel=dict(bgcolor="#1d2733", font_color="#fff", bordercolor="#1d2733", font_family=FONT))
    fig.update_xaxes(visible=False, range=[0, top * 1.16], fixedrange=True)    # room for the % label after the longest bar
    fig.update_yaxes(visible=False, range=[len(r) - 0.5, -0.5], fixedrange=True)
    return fig


# ---------------------------------------------------------------- side panel
def day_chart(cam: int) -> go.Figure:
    """Car traffic (cars, buses, trucks) of one camera over the selected day (30-min rolling mean), wet-road periods shaded, chosen time marked."""
    c = d[d.camera_id == cam].set_index("time").reindex(TIMES)
    xs = pd.to_datetime(day + " " + pd.Series(TIMES))
    fig = go.Figure()
    wet = c.wet.fillna(False).astype(bool).values
    i = 0
    while i < len(TIMES):                                   # one band per run of wet slots
        if wet[i]:
            j = i
            while j + 1 < len(TIMES) and wet[j + 1]:
                j += 1
            fig.add_vrect(x0=xs[i], x1=xs[j] + pd.Timedelta(minutes=10), fillcolor="rgba(37,125,224,.16)", line_width=0, layer="below")
            i = j + 1
        else:
            i += 1
    smooth = c.congestion4.rolling(3, center=True, min_periods=2).mean()
    fig.add_scatter(x=xs, y=c.cong_norm.values, mode="lines", line=dict(color="#9aa3ad", width=1.5, dash="dot"),
                    name="ปกติ", hovertemplate="ปกติ %{y:.0%}<extra></extra>")
    fig.add_scatter(x=xs, y=smooth.values, mode="lines", line=dict(color=TRAFFIC_LINE, width=2),
                    name="รถยนต์", hovertemplate="รถยนต์ %{y:.0%}<extra></extra>")
    fig.add_vline(x=pd.Timestamp(f"{day} {t}"), line=dict(color="#1d2733", width=1.5))
    top = np.nanmax(np.r_[smooth.values, c.cong_norm.values, 1.0]) * 1.08
    fig.update_layout(margin=dict(l=0, r=20, t=6, b=0), showlegend=False, plot_bgcolor="#fff",   # r: room for the 21:00 label
                      paper_bgcolor="#fff", hovermode="x unified", font=dict(family=FONT, size=11, color="#59626e"),
                      hoverlabel=dict(bgcolor="#1d2733", font_color="#fff", bordercolor="#1d2733"))
    fig.update_xaxes(tickformat="%H:%M", hoverformat="%H:%M", dtick=3 * 3600 * 1000, showgrid=False, linecolor="#e4e7eb",
                     ticks="", range=[xs.iloc[0], xs.iloc[-1] + pd.Timedelta(minutes=10)], automargin=True)
    fig.update_yaxes(range=[0, top], tickformat=".0%", dtick=0.5, gridcolor="#eef0f3", zeroline=False, automargin=True)
    return fig


def panel(cam: int):
    """Side panel: the selected camera at the chosen time."""
    c = cams.set_index("camera_id").loc[cam]
    row = d[(d.camera_id == cam) & (d.time == t)]
    r = None if row.empty else row.iloc[0]
    shot = "" if r is None else f" · ภาพเวลา {r.ts:%H:%M} น."
    road = c.road_name if isinstance(c.road_name, str) else "ไม่มีชื่อถนนใน OpenStreetMap"
    st.markdown(f'<div class="p-id">กล้อง {cam}{shot}</div><div class="p-name" title="{c["name"]}">{c["name"]}</div>'
                f'<div class="p-road">{road}</div>', unsafe_allow_html=True)
    f = IMG_ROOT / r.file if r is not None and isinstance(r.file, str) else None
    if f is not None and f.exists():
        st.image(str(f), width="stretch")
    else:
        why = "ไม่มีภาพในช่วงนี้ (ภาพเสียหรือภาพค้าง)" if r is None else "ไม่พบไฟล์ภาพ"
        st.markdown(f'<div class="p-noimg">{why}</div>', unsafe_allow_html=True)

    if r is None:
        wet_txt = car_txt = "ไม่มีข้อมูล ณ เวลานี้"
    else:
        wet_txt = ("ไม่มีข้อมูลนอกช่วง 06:30–18:15" if pd.isna(r.wet) else
                   f'<i class="dot" style="background:rgb({BLUE[0]},{BLUE[1]},{BLUE[2]})"></i><b>เปียก</b>' if r.wet else
                   '<i class="dot" style="background:#c3c9d0"></i><b>แห้ง</b>')
        _, lab, col = TRAFFIC[traffic_level(r.congestion4)]
        vs = round(100 * (r.congestion4 / r.cong_norm - 1)) if pd.notna(r.cong_norm) and r.cong_norm > 0 else None
        car_txt = (f'<i class="dot" style="background:rgb({col[0]},{col[1]},{col[2]})"></i><b>{lab}</b> ({100 * r.congestion4:.0f}%)'
                   + (" · ไม่มีค่าปกติให้เทียบ" if vs is None else f" · เทียบปกติ {vs:+d}%"))
    wet_runs = drying[(drying.camera_id == cam) & ~drying.censored].wet_minutes
    dry_txt = (f"ครั้งละราว {wet_runs.median():.0f} นาที (ค่ากลางจาก {len(wet_runs)} ครั้งในสัปดาห์)" if len(wet_runs)
               else "ไม่มีข้อมูล (ไม่พบช่วงที่ถนนเปียกแล้วกลับมาแห้ง)")
    with st.container(key="pchart"):
        st.markdown(f'<div class="p-rows"><span>ถนน</span><span>{wet_txt}</span><span>รถยนต์</span><span>{car_txt}</span>'
                    f'<span>เปียกค้าง</span><span>{dry_txt}</span></div>'
                    '<div class="legend p-legend"><span><i class="line" style="background:' + TRAFFIC_LINE + '"></i>รถยนต์ทั้งวัน (เฉลี่ย 30 นาที)</span>'
                    '<span><i class="line dash"></i>ปกติของกล้องนี้</span>'
                    '<span><i class="swatch" style="background:rgba(37,125,224,.25)"></i>ถนนเปียก</span></div>',
                    unsafe_allow_html=True)
        st.plotly_chart(day_chart(cam), theme=None, config={"displayModeBar": False}, key="daychart", height="stretch")


# ---------------------------------------------------------------- ranking (left) + map (middle) + selected camera (right)
def _recenter():
    st.session_state.recenter = not st.session_state.get("recenter", False)


cam = selected_camera()
rcol, mcol, pcol = st.columns([1, 3, 1], gap="xxsmall")    # ranking and panel widths are fixed in the CSS
with mcol, st.container(horizontal=True, key="mapctl"):    # map switches, drawn over the top-left of the map
    st.session_state.setdefault("basemap", st.session_state.get("keep_basemap", "map"))
    st.session_state.setdefault("rain_on", st.session_state.get("keep_rain_on", True))
    basemap = st.segmented_control("แผนที่พื้นหลัง", list(BASEMAPS), format_func=lambda k: BASEMAPS[k][0], required=True, key="basemap",
                                   label_visibility="collapsed")
    rain_on = st.toggle("แสดงฝน", key="rain_on")
    st.session_state.keep_basemap, st.session_state.keep_rain_on = basemap, rain_on
rain = rain_layer(s) if rain_on else None
# rain scale drawn like a weather-map key: one cell per colour stop, its value written in the cell
ramp = ", ".join(f"rgba({r},{g},{b},{RAIN_ALPHA}) {100 * (i + 0.5) / len(RAIN_STOPS):.1f}%"
                 for i, (_, (r, g, b)) in enumerate(RAIN_STOPS))
rain_cells = "".join(f"<b>{round(100 * x)}</b>" for x, _ in RAIN_STOPS)
rain_key = ("" if not rain_on else
            "<div><span>ฝน: ไม่มีข้อมูลนอกช่วง 06:30–18:15</span></div>" if not in_window else
            "<div><span>ฝน: ไม่มีภาพในช่วงนี้</span></div>" if n == 0 else
            '<div><span>% ฝน</span>'
            f'<span class="rainbar" style="background:linear-gradient(90deg, {ramp})">{rain_cells}</span></div>')
legend = (rain_key
          + '<div><span>รถยนต์ในภาพ:</span>'
          + "".join(f'<span><i class="dot" style="background:rgb({c[0]},{c[1]},{c[2]})"></i>{lab}</span>' for _, lab, c in TRAFFIC)
          + '<span><i class="dot" style="background:#c3c9d0;width:8px;height:8px"></i>ไม่มีภาพ</span></div>'
          + '<div><span><i class="diamond"></i>ร้องเรียนจาก Traffy Fondue</span></div>')
# Streamlit moves the map only when the starting view in the chart changes, and only the keys that changed, so the
# centre button nudges every key by a hair (1e-9) to send the map back to the starting view.
eps = 1e-9 if st.session_state.get("recenter") else 0.0
atlas, mapping = icon_atlas()
icons = dict(get_position="[longitude, latitude]", get_icon="icon", icon_atlas=pdk.types.String(atlas), icon_mapping=mapping)
deck = pdk.Deck(
    layers=([rain] if rain is not None else []) + [
        pdk.Layer("IconLayer", flood_marks(flood), id="flood", get_size=18, pickable=True, **icons),
        pdk.Layer("IconLayer", dots(s), id="cams", get_size=580, size_units=pdk.types.String("meters"),
                  size_min_pixels=14, size_max_pixels=36, pickable=True, **icons),
        pdk.Layer("IconLayer", cams[cams.camera_id == cam][["latitude", "longitude"]].assign(icon=str(I_RING)), id="sel",
                  get_size=880, size_units=pdk.types.String("meters"), size_min_pixels=26, size_max_pixels=50, **icons)],
    initial_view_state=pdk.ViewState(latitude=float(cams.latitude.min() + cams.latitude.max()) / 2 + eps,  # all 100 cameras in view
                                     longitude=float(cams.longitude.min() + cams.longitude.max()) / 2 + eps,  # on a 1920 px screen
                                     zoom=11.3 + eps, pitch=eps, bearing=eps),
    tooltip={"html": "<b>{name}</b><br/>{l1}<br/>{l2}",
             "style": {"backgroundColor": "#1d2733", "color": "#fff", "fontSize": "13px", "fontFamily": FONT}},
    map_style=BASEMAPS[basemap][1])
with rcol.container(key="box_rank", height="stretch"):
    n_ranked = int(s.congestion4.notna().sum())
    st.markdown(f'<div class="box-title">อันดับรถยนต์ในภาพ ณ {t} น.</div>', unsafe_allow_html=True)
    found = place_search("q_rank", cams)
    r = ranked(s, found)
    with st.container(key="rank_scroll"):
        if len(r):
            rank_key = f"rank_{cam}"       # a new key once the camera changes, so clicking the same bar again still works
            st.plotly_chart(rank_chart(r, cam), theme=None, config={"displayModeBar": False}, key=rank_key,
                            on_select=lambda k=rank_key: _pick_in_ranking(k), selection_mode="points")
        else:
            why = ("ไม่มีภาพในช่วงนี้" if not n_ranked else "ไม่พบสถานที่ที่ค้นหา" if not found else
                   f"พบ {len(found)} กล้องที่ตรงกับคำค้น แต่ไม่มีภาพ ณ {t} น.")
            st.markdown(f'<div class="box-sub">{why}</div>', unsafe_allow_html=True)
with mcol:
    if n < FULL_CAMS:
        st.markdown(f'<div class="gapnote">มีภาพจาก {n}/100 กล้องในช่วงนี้ (ภาพเสียหรือภาพค้าง)'
                    + (" · ตัวเลขช่วงนี้ไม่แสดง" if n < MIN_CAMS else "") + "</div>", unsafe_allow_html=True)
    st.pydeck_chart(deck, height="stretch", on_select=_pick_on_map, selection_mode="single-object", key="map")
    st.button(":material/my_location:", key="recenter_btn", on_click=_recenter, help="กลับไปมุมมองเริ่มต้น (เห็นกล้องครบ 100 ตัว)")
    st.markdown(f'<div class="map-legend">{legend}</div>', unsafe_allow_html=True)
with pcol.container(key="panel", height="stretch"):
    panel(cam)


@st.fragment(run_every=PLAY_STEP if st.session_state.playing else None)
def _ticker():
    """While playing, move the time one step and rerun the page. Skips the pass made inside a full page run."""
    if st.session_state.full_run or not st.session_state.playing:
        return
    i = TIMES.index(st.session_state.t)
    if i + 1 < len(TIMES):
        st.session_state.t_next = TIMES[i + 1]
    else:
        st.session_state.playing = False      # stop at 21:00
    st.rerun()


st.session_state.full_run = True
_ticker()
st.session_state.full_run = False
