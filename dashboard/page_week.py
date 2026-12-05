"""Week page: car traffic over the day for the whole week first, with rain as the second layer: how much traffic
changes when the road is wet, what happens around the moment it turns wet, and which roads stay wet longest.
Car traffic = cars, buses and trucks in frame (motorcycles not counted), shown as "รถยนต์".

Model numbers come from rain_effect.json (built by build_rain_effect.py with the same model as the analysis code).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import BLUE, FONT, MIN_CAMS, TAG_CAR, TAG_INFO, TAG_RAIN, TIMES, TRAFFIC_LINE, header, load, place_search

ROW_MIN_H = 220                     # the two chart rows share the window height, but never get shorter than this
DRY_ROW_H = 54                      # px per camera in the slow-drying list (it scrolls inside its own box)
DRY_LABEL_W, DRY_R = 210, 22        # px left of the rows for the place names, and right of them
DRY_PAD = 0.12                      # empty band above and below each row's lines, in row heights
WEEKEND = {"2026-08-29", "2026-08-30"}
LABEL = {"all": "ทุกวัน", "weekday": "วันธรรมดา", "weekend": "วันหยุด"}
DAYS_TXT = {"all": "25–31 ส.ค.", "weekday": "อ. 25 – ศ. 28 และ จ. 31 ส.ค.", "weekend": "ส. 29 – อา. 30 ส.ค."}
ONSET_FROM, ONSET_TO, ONSET_BIN = -60, 120, 30   # minutes around the moment a camera's road turns wet, 30-min bins
BOOT = 1000                         # bootstrap draws (cameras resampled) for the onset chart's 95% interval
ALWAYS_WET = 0.20                   # a camera whose road reads wet in more than this share of daylight slots over the week
                                    # (typical camera: about 7%) is left out of the wet-spell views: onset, card 4, slow-drying list
WET_SHADE_FROM = 0.05               # traffic chart: time slots where at least this share of cameras sees a wet road are shaded
SIG, NOT_SIG = TRAFFIC_LINE, "#8d99a6"
DAY_LINE = {"all": TRAFFIC_LINE, "weekday": "#00b894", "weekend": "#6a4ce2"}   # traffic chart; blue stays for rain
EFFECT_GROUPS = [("all", "ทั้งวัน", "06:30–18:15"),               # model groups: (key, heading, hours with a wet-road reading)
                 ("peak", "ช่วงเร่งด่วน", "07:00–09:59 · 16:00–18:15"),
                 ("offpeak", "นอกช่วงเร่งด่วน", "06:30–06:59 · 10:00–15:59")]
EFFECT_LABEL_W = 78                 # px left of the model chart for the day-type names; headings start at the far left
EFFECT_HEAD = 0.85                  # model chart: heading to first row, in row heights (rows are 1 apart)

st.markdown("""
<style>
/* the page is exactly one window tall: the charts take whatever height the header and cards leave, so they grow in
   full screen (F11) and shrink back without a scrollbar. Left half: traffic on top, onset | effect below, the two
   rows sharing the height; right half: the slow-drying roads, full height */
.block-container { height: 100dvh; padding-bottom: 4px !important; display: flex; flex-direction: column; }
.block-container > [data-testid="stVerticalBlock"] { flex: 1 1 0; min-height: 0; }
[data-testid="stLayoutWrapper"]:has(.st-key-leftcol) { flex: 1 1 0; min-height: calc(2 * ROW_MIN_Hpx + 4px); }
[data-testid="stHorizontalBlock"]:has(.st-key-leftcol) { height: 100%; }
.st-key-leftcol { height: 100%; min-height: 0; }
.st-key-leftcol > [data-testid="stLayoutWrapper"] { flex: 1 1 0; min-height: ROW_MIN_Hpx; }
.st-key-leftcol [data-testid="stHorizontalBlock"] { height: 100%; }
[class*="st-key-box"] { height: 100%; min-height: 0; }
:is(.st-key-traffic, .st-key-effect, .st-key-onset) { flex: 1 1 0 !important; min-height: 0; }
/* slow-drying roads: the rows scroll inside their box, under a time scale that stays put */
.st-key-box_drying > :has(.st-key-dry_scroll) { flex: 1 1 0; min-height: 0; display: flex; flex-direction: column; }
.st-key-dry_scroll { flex: 1 1 0; min-height: 0; overflow-y: auto; overflow-x: hidden; scrollbar-width: thin; gap: 0; }
.st-key-dry_scroll > .st-key-drying { flex: 1 1 0 !important; }  /* few rows share the box; many keep a fixed row height and scroll */
.st-key-dry_scroll > [data-testid="stElementContainer"]:has(.tax) { position: sticky; top: 0; z-index: 2; background: #fff; }
.tax { position: relative; height: 20px; font-size: 12px; color: #59626e; margin: 0 DRY_Rpx 0 DRY_LABEL_Wpx;
       border-bottom: 1px solid #e4e7eb; }
.tax span { position: absolute; top: 0; transform: translateX(-50%); white-space: nowrap; }
.st-key-filters { padding-top: 0; }
.nw { white-space: nowrap; }        /* subtitles wrap only between their " · " parts, never inside a Thai word */
/* short window (1366 x 768): the lower row (onset | model) gets more of the height than the traffic chart */
@media (max-height: 860px) {
  .st-key-leftcol > [data-testid="stLayoutWrapper"]:has(.st-key-effect) { flex-grow: 1.3; }
}
</style>
""".replace("ROW_MIN_H", str(ROW_MIN_H)).replace("DRY_LABEL_W", str(DRY_LABEL_W)).replace("DRY_R", str(DRY_R)),
            unsafe_allow_html=True)

cams, obs, drying, traffy, rainy = load()
wet_share = obs.dropna(subset=["wet"]).assign(w=lambda d: d.wet.astype(float)).groupby("camera_id").w.mean()
always_wet = set(wet_share[wet_share > ALWAYS_WET].index)          # road looks wet nearly all day, rain or not
spells = drying[~drying.camera_id.isin(always_wet)]               # wet spells the week page uses
st.session_state.playing = False             # the player lives on the day page
res = json.loads(Path(__file__).with_name("rain_effect.json").read_text(encoding="utf-8"))

right = header("ข้อมูล 7 วัน 25–31 ส.ค. 2026 · เทียบภาพตอนถนนเปียกกับตอนแห้ง ในกล้องและชั่วโมงเดียวกัน", active=2)
with right.container(key="filters"):
    st.session_state.setdefault("daytype", st.session_state.get("keep_daytype", "all"))
    dt = st.segmented_control("ประเภทวัน", list(LABEL), required=True, key="daytype", label_visibility="collapsed",
                              format_func=LABEL.get, width="stretch")
    st.session_state.keep_daytype = dt
    st.markdown(f'<div class="sub" style="margin:4px 0 0">{LABEL[dt]}: {DAYS_TXT[dt]}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------- data
def of_type(o: pd.DataFrame, daytype: str) -> pd.DataFrame:
    return o if daytype == "all" else o[o.day.isin(WEEKEND) == (daytype == "weekend")]


@st.cache_data
def traffic_by_time(daytype: str) -> pd.DataFrame:
    """Car traffic and wet-road share per 10-min time of day: mean over cameras for each day, then over the days
    of the chosen type (10-min slots with too few cameras left out)."""
    s = of_type(obs, daytype).groupby(["day", "time"]).agg(n=("camera_id", "nunique"), c4=("congestion4", "mean"),
                                                          wet=("wet", "mean"))
    t = s[s.n >= MIN_CAMS].groupby("time")[["c4", "wet"]].mean().astype(float).reindex(TIMES)
    t["smooth"] = t.c4.rolling(3, center=True, min_periods=2).mean()          # 30-minute running mean
    return t


@st.cache_data
def onset_effect(daytype: str) -> tuple[pd.DataFrame, int]:
    """Car traffic around the moment a camera's road turns wet, vs that camera's dry-road normal for the hour
    and day type, in 30-minute bins. Interval: 95% bootstrap, resampling cameras."""
    ev = of_type(spells[["camera_id", "onset", "day"]], daytype)
    x = ev.merge(pd.DataFrame({"m": np.arange(ONSET_FROM, ONSET_TO, 10)}), how="cross")
    x["slot"] = x.onset + pd.to_timedelta(x.m, unit="min")
    x = x.merge(obs.dropna(subset=["cong_norm"])[["camera_id", "slot", "congestion4", "cong_norm"]], on=["camera_id", "slot"])
    x["bin"] = x.m // ONSET_BIN * ONSET_BIN
    g = x.groupby(["camera_id", "bin"])[["congestion4", "cong_norm"]].sum().unstack(fill_value=0)
    c, nm = g["congestion4"].values, g["cong_norm"].values               # cameras x bins
    draws = np.random.default_rng(0).integers(0, len(c), (BOOT, len(c)))
    boot = 100 * (c[draws].sum(1) / nm[draws].sum(1) - 1)
    out = pd.DataFrame({"bin": g["congestion4"].columns, "pct": 100 * (c.sum(0) / nm.sum(0) - 1),
                        "lo": np.percentile(boot, 2.5, axis=0), "hi": np.percentile(boot, 97.5, axis=0)})
    return out, len(ev)


@st.cache_data
def camera_by_time(daytype: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Per camera (rows) and 10-min time of day (columns): car traffic averaged over the days of the type as a 30-min
    running mean, the number of those days its road was wet, and the number of days with a wet-road reading."""
    o = of_type(obs, daytype)
    c4 = o.pivot_table(index="camera_id", columns="time", values="congestion4", aggfunc="mean").reindex(columns=TIMES)
    c4 = c4.T.rolling(3, center=True, min_periods=2).mean().T
    w = o.dropna(subset=["wet"]).assign(wet=lambda d: d.wet.astype(int))
    wet = w.pivot_table(index="camera_id", columns="time", values="wet", aggfunc="sum").reindex(columns=TIMES)
    seen = w.pivot_table(index="camera_id", columns="time", values="wet", aggfunc="count").reindex(columns=TIMES)
    return c4, wet, seen


dr = of_type(spells[~spells.censored], dt)

# ---------------------------------------------------------------- 4 cards
eff = res["effect"][dt]
peak_txt = "ช่วงเร่งด่วน 07:00–09:59 และ 16:00–18:15 น. (ถนนเปียกดูได้ถึง 18:15)"
model_txt = ("เทียบภาพตอนถนนเปียกกับตอนแห้ง โดยคุมผลของกล้อง ชั่วโมง และวันที่ (FE-OLS, SE แยกตามกล้อง) "
             "รถยนต์ = รถเก๋ง/กระบะ + 2.5×บัส + 2×บรรทุก โดย 100% คือช่วงรถมากของกล้องนั้น (มีแค่ 5% ของภาพที่รถมากกว่านี้) ไม่นับมอเตอร์ไซค์")


def effect_card(col, label: str, e: dict, help_txt: str):
    sig = e["p"] < 0.05
    col.metric(label, f"{e['pct']:+.1f}%", delta=f"{'มีนัยสำคัญ' if sig else 'ยังสรุปไม่ได้'} (p = {e['p']:.2f})",
               delta_color=TAG_CAR if sig else TAG_INFO, delta_arrow="off", border=True, help=help_txt)


t_sel = traffic_by_time(dt)
i_peak = int(np.nanargmax(t_sel.smooth.values))
k = st.columns(4, gap="xxsmall")
k[0].metric("เวลาที่รถยนต์มากสุด", f"{TIMES[i_peak]} น.", delta=f"{100 * t_sel.smooth.iloc[i_peak]:.0f}% · {LABEL[dt]}",
            delta_color=TAG_CAR, delta_arrow="off", border=True,
            help="เส้นหนาในกราฟแรก: รวมทุกกล้อง เฉลี่ย 30 นาที · 100% = ช่วงรถมากของแต่ละกล้อง (มีแค่ 5% ของภาพที่รถมากกว่านี้)")
effect_card(k[1], "รถยนต์ตอนถนนเปียก · ช่วงเร่งด่วน", eff["peak"], f"{peak_txt} · {model_txt}")
effect_card(k[2], "รถยนต์ตอนถนนเปียก · นอกช่วงเร่งด่วน", eff["offpeak"], f"ช่วงกลางวันที่เหลือ · {model_txt}")
k[3].metric("ถนนเปียกค้าง (ค่ากลาง)", f"{dr.wet_minutes.median():.0f} นาที" if len(dr) else "–",
            delta=f"จาก {len(dr)} ครั้ง" if len(dr) else None, delta_color=TAG_RAIN, delta_arrow="off", border=True,
            help="นาทีตั้งแต่กล้องเห็นถนนเริ่มเปียกจนกลับมาแห้ง ไม่นับครั้งที่ยังเปียกอยู่ตอนหมดช่วงกลางวัน "
                 f"และไม่นับ {len(always_wet)} กล้องที่ภาพถนนดูเปียกเกิน {ALWAYS_WET:.0%} ของช่วงกลางวันทั้งสัปดาห์ "
                 "(กล้องทั่วไปราว 7%) เพราะถนนดูเปียกแทบตลอดไม่ว่าฝนจะตกหรือไม่")


# ---------------------------------------------------------------- charts
XS = pd.to_datetime("2026-08-31 " + pd.Series(TIMES))                    # any date: only the time of day is shown
STEP = pd.Timedelta(minutes=10)


def layout(fig: go.Figure, **kw) -> go.Figure:
    fig.update_layout(**dict(dict(margin=dict(l=0, r=8, t=8, b=0), showlegend=False, plot_bgcolor="#fff",
                                  paper_bgcolor="#fff", font=dict(family=FONT, size=12, color="#59626e"),
                                  hoverlabel=dict(bgcolor="#1d2733", font_color="#fff", bordercolor="#1d2733",
                                                  font_family=FONT)), **kw))
    return fig


def time_axes(fig: go.Figure, top: float):
    fig.update_xaxes(tickformat="%H:%M", hoverformat="%H:%M น.", dtick=3 * 3600 * 1000,
                     range=[XS.iloc[0], XS.iloc[-1] + STEP], showgrid=False, linecolor="#e4e7eb", ticks="", automargin=True)
    fig.update_yaxes(range=[0, top], tickformat=".0%", dtick=0.2, gridcolor="#eef0f3", zeroline=False, automargin=True)


def peak_label(fig: go.Figure, y: pd.Series, color: str, text: str, label_y: float):
    """Dot on the line's highest point, label at label_y with a thin leader down to it."""
    i = int(np.nanargmax(y.values))
    fig.add_scatter(x=[XS[i]], y=[y.iloc[i]], mode="markers", marker=dict(size=9, color=color, line=dict(color="#fff", width=2)),
                    hoverinfo="skip", cliponaxis=False)
    fig.add_annotation(x=XS[i], y=y.iloc[i], ax=XS[i], ay=label_y, axref="x", ayref="y", standoff=6, showarrow=True,
                       text=f"{text}สูงสุด {TIMES[i]} น. · {100 * y.iloc[i]:.0f}%", arrowhead=0, arrowwidth=1,
                       arrowcolor="#8d99a6", font=dict(size=12, color="#3d4652"), bgcolor="rgba(255,255,255,.85)",
                       yanchor="bottom")


def traffic_chart() -> go.Figure:
    """Traffic over the day as three lines (every day, weekdays, weekend; all cameras), the chosen day type drawn
    thicker with its busiest time marked; time slots where its cameras saw wet roads shaded blue, darker where more
    of them did."""
    fig = go.Figure()
    for x, w in zip(XS, t_sel.wet):
        if pd.notna(w) and w >= WET_SHADE_FROM:
            fig.add_vrect(x0=x, x1=x + STEP, fillcolor=f"rgba({BLUE[0]},{BLUE[1]},{BLUE[2]},{min(0.55, 0.9 * w):.2f})",
                          line_width=0, layer="below")
    for g in LABEL:
        on = g == dt
        fig.add_scatter(x=XS, y=traffic_by_time(g).smooth, mode="lines", opacity=1 if on else 0.7,
                        line=dict(color=DAY_LINE[g], width=3 if on else 2),
                        hovertemplate=f"{LABEL[g]} %{{y:.0%}}<extra></extra>")
    wet_txt = ["ไม่มีข้อมูลถนนเปียก (นอก 06:30–18:15)" if pd.isna(w) else f"ถนนเปียก {100 * w:.0f}% ของกล้อง ({LABEL[dt]})"
               for w in t_sel.wet]
    fig.add_scatter(x=XS, y=t_sel.smooth, mode="lines", line=dict(color=f"rgb({BLUE[0]},{BLUE[1]},{BLUE[2]})", width=0),
                    customdata=wet_txt, hovertemplate="%{customdata}<extra></extra>")     # hover row only, no line
    top = max(float(traffic_by_time(g).smooth.max()) for g in LABEL) * 1.18
    peak_label(fig, t_sel.smooth, DAY_LINE[dt], f"{LABEL[dt]} ", top * 0.95)
    layout(fig, margin=dict(l=0, r=22, t=18, b=0), hovermode="x unified")     # r: room for the 21:00 label
    time_axes(fig, top)
    return fig


def signed(v: float) -> str:
    """+5.3 / -4.8, and a plain 0.0 rather than +0.0."""
    return "0.0" if round(v, 1) == 0 else f"{v:+.1f}"


def effect_chart() -> go.Figure:
    """Model estimate with its 95% interval for the whole day, rush hours and the rest of the day: a heading with the
    hours over each group, one row per day type under it. The chosen day type in full colour, filled orange where
    p < 0.05."""
    fig = go.Figure()
    lim = max(abs(e["pct"]) + e["ci"] for g in LABEL for e in res["effect"][g].values()) * 1.1
    tickvals, ticktext = [], []
    stride = EFFECT_HEAD + len(LABEL)                                    # heading, then one row per day type
    for k, (per, pname, hours) in enumerate(EFFECT_GROUPS):
        top = stride * k
        fig.add_annotation(x=0, xref="paper", xshift=-EFFECT_LABEL_W, xanchor="left", y=top, yanchor="middle",
                           showarrow=False, font=dict(size=12, color="#1d2733"),
                           text=f"<b>{pname}</b>  <span style='color:#8d99a6'>{hours} น.</span>")
        fig.add_shape(type="line", x0=0, x1=0, y0=top + EFFECT_HEAD - 0.5, y1=top + stride - 0.5,
                      line=dict(color="#59626e", width=1))
        for i, g in enumerate(LABEL):
            e, on = res["effect"][g][per], g == dt
            sig = e["p"] < 0.05
            col = SIG if sig else NOT_SIG
            y = [top + EFFECT_HEAD + i]
            tickvals.append(y[0])
            ticktext.append(f"<b>{LABEL[g]}</b>" if on else LABEL[g])
            fig.add_scatter(x=[e["pct"] + e["ci"]], y=y, mode="text", text=[f"  {signed(e['pct'])}%"], opacity=1 if on else 0.4,
                            textposition="middle right", textfont=dict(size=11, color="#3d4652"), hoverinfo="skip",
                            cliponaxis=False)                            # value beside the interval, never on another row
            fig.add_scatter(x=[e["pct"]], y=y, mode="markers", cliponaxis=False, opacity=1 if on else 0.35,
                            marker=dict(size=10, color=col if sig else "#fff", line=dict(color=col, width=2)),
                            error_x=dict(type="data", array=[e["ci"]], color=col, thickness=2, width=5),
                            hovertemplate=(f"{pname} ({hours} น.) · {LABEL[g]}<br>รถยนต์ตอนถนนเปียก {signed(e['pct'])}% "
                                           f"(ช่วงความเชื่อมั่น 95%: {e['pct'] - e['ci']:+.1f}% ถึง {e['pct'] + e['ci']:+.1f}%)"
                                           f"<br>p = {e['p']:.3f} · ภาพถนนเปียก {e['n_wet']:,} ภาพ<extra></extra>"))
    layout(fig, margin=dict(l=EFFECT_LABEL_W, r=8, t=4, b=0))
    fig.update_xaxes(range=[-lim, lim * 1.5], ticksuffix="%", showgrid=False, zeroline=False, automargin=True,
                     nticks=5)                                       # right-hand room for the value labels
    fig.update_yaxes(range=[stride * len(EFFECT_GROUPS) - 0.5, -0.6], tickvals=tickvals, ticktext=ticktext,
                     showgrid=False, zeroline=False, ticks="", automargin=False, tickfont=dict(size=11, color="#3d4652"))
    return fig


def onset_chart() -> go.Figure:
    """Traffic in 30-minute steps before and after the road turns wet; filled orange where the interval clears 0."""
    e, _ = onset_effect(dt)
    mid = e.bin + ONSET_BIN / 2
    sig = ((e.lo > 0) | (e.hi < 0)).values
    names = [f"{abs(b)}–{abs(b + ONSET_BIN)} นาที{'ก่อน' if b < 0 else 'หลัง'}ถนนเริ่มเปียก" for b in e.bin]
    fig = go.Figure()
    fig.add_hline(y=0, line=dict(color="#59626e", width=1))
    fig.add_vline(x=0, line=dict(color="#1d2733", width=1.5, dash="dash"))
    fig.add_annotation(x=0, y=0, yref="paper", text="ถนนเริ่มเปียก", showarrow=False, xanchor="left", yanchor="bottom",
                       xshift=6, yshift=2, font=dict(size=12, color="#1d2733"))     # bottom: the points sit above 0
    fig.add_scatter(x=mid, y=e.pct, mode="lines", line=dict(color="#c3c9d0", width=1.5), hoverinfo="skip")
    fig.add_scatter(x=mid, y=e.pct, mode="markers+text",
                    marker=dict(size=11, color=[SIG if s else "#fff" for s in sig],
                                line=dict(color=[SIG if s else NOT_SIG for s in sig], width=2)),
                    error_y=dict(type="data", symmetric=False, array=e.hi - e.pct, arrayminus=e.pct - e.lo,
                                 color="#c3c9d0", thickness=2, width=5),
                    text=[f"{v:+.1f}%" if s else "" for v, s in zip(e.pct, sig)], textposition="middle right",
                    textfont=dict(size=11, color="#3d4652"),
                    customdata=[f"{nm}<br>รถยนต์ {p:+.1f}% เทียบปกติ (ช่วงความเชื่อมั่น 95%: {lo:+.1f}% ถึง {hi:+.1f}%)"
                                for nm, p, lo, hi in zip(names, e.pct, e.lo, e.hi)],
                    hovertemplate="%{customdata}<extra></extra>")
    lim = max(max(abs(f.lo).max(), abs(f.hi).max()) for f in (onset_effect(g)[0] for g in LABEL)) * 1.15
    layout(fig)
    fig.update_xaxes(range=[ONSET_FROM - 5, ONSET_TO + 15], tickvals=list(range(ONSET_FROM, ONSET_TO + 1, ONSET_BIN)),
                     ticktext=[f"{v:+d}" if v else "0" for v in range(ONSET_FROM, ONSET_TO + 1, ONSET_BIN)],
                     title=dict(text="นาที นับจากถนนเริ่มเปียก", font=dict(size=12), standoff=10), showgrid=False, zeroline=False,
                     automargin=True)
    fig.update_yaxes(range=[-lim, lim], ticksuffix="%", gridcolor="#eef0f3", zeroline=False, automargin=True)
    return fig


def drying_rank() -> pd.DataFrame:
    """Cameras whose road dried at least twice in the chosen day type, longest median wet spell first, with their
    place in that order."""
    g = dr.groupby("camera_id").wet_minutes.agg(["median", "size"]).query("size >= 2")
    g = g.sort_values(["median", "size"], ascending=False)
    return g.assign(rank=np.arange(1, len(g) + 1))


def drying_chart(g: pd.DataFrame) -> go.Figure:
    """One row per camera in `g`, in its order: that camera's car traffic over the day as the same three lines as the
    traffic chart, and the times its road was wet shaded blue, darker on more of the days. Every row has the same
    scale. The rows share one axis (row i from the top spans y = n-1-i .. n-i), so a long list stays light."""
    n = len(g)
    top = max(float(camera_by_time(d)[0].max().max()) for d in LABEL) * 1.02   # all cameras and day types: a fixed scale
    lines = {d: camera_by_time(d)[0].reindex(g.index) for d in LABEL}
    wet, seen = (x.reindex(g.index) for x in camera_by_time(dt)[1:])
    names = cams.set_index("camera_id").name
    span = 1 - 2 * DRY_PAD
    x_row = list(XS) + [XS.iloc[-1]]                                 # extra point with y = NaN breaks the line between rows
    x_end = XS.iloc[-1] + STEP
    bars, hover, labels, base = [], [], [], ([], [])
    ys = {d: [] for d in LABEL}
    for i, (cam, m, k, rank) in enumerate(zip(g.index, g["median"], g["size"], g["rank"])):
        b = n - 1 - i
        for d in LABEL:
            ys[d] += list(b + DRY_PAD + span * lines[d].loc[cam].values / top) + [np.nan]
        base[0].extend([XS.iloc[0], x_end, x_end])
        base[1].extend([b + DRY_PAD] * 2 + [np.nan])
        share = (wet.loc[cam] / seen.loc[cam]).astype(float)
        bars += [(x + STEP / 2, b + DRY_PAD / 2, f"rgba({BLUE[0]},{BLUE[1]},{BLUE[2]},{0.12 + 0.43 * s:.2f})")
                 for x, s in zip(XS, share) if s > 0]
        row_vals = {d: lines[d].loc[cam].values for d in LABEL}
        for j, (tm, s, w, v) in enumerate(zip(TIMES, share, wet.loc[cam], seen.loc[cam])):
            wet_txt = "ไม่มีข้อมูลถนนเปียก (นอก 06:30–18:15)" if pd.isna(s) else f"ถนนเปียก {int(w)} จาก {int(v)} วัน ({LABEL[dt]})"
            vals = " · ".join(f"{LABEL[d]} {row_vals[d][j]:.0%}" if pd.notna(row_vals[d][j]) else f"{LABEL[d]} –"
                              for d in LABEL)
            hover.append(f"<b>{rank}. {names[cam]}</b> · กล้อง {cam}<br>{tm} น. · {wet_txt}<br>รถยนต์ {vals}")
        nm = names[cam].split(" · ")[0]
        nm = nm if len(nm) <= 20 else nm[:19] + "…"
        labels.append(f"<b>{rank}. {nm}</b> · {cam}<br><span style='color:#59626e'>เปียกค้าง {m:.0f} นาที · {k} ครั้ง</span>")
    fig = go.Figure()
    if bars:
        bx, bb, bc = zip(*bars)
        fig.add_bar(x=bx, y=[1 - DRY_PAD] * len(bx), base=bb, width=STEP.total_seconds() * 1000, hoverinfo="skip",
                    marker=dict(color=list(bc), line_width=0))
    fig.add_scatter(x=base[0], y=base[1], mode="lines", line=dict(color="#e4e7eb", width=1), hoverinfo="skip")
    for d in sorted(LABEL, key=lambda d: d == dt):                   # the chosen day type drawn last, on top
        on = d == dt
        fig.add_scatter(x=x_row * n, y=ys[d], mode="lines", opacity=1 if on else 0.55, hoverinfo="skip",
                        line=dict(color=DAY_LINE[d], width=2.2 if on else 1.2))
    fig.add_scatter(x=list(XS) * n, y=np.repeat(np.arange(n - 1, -1, -1) + 0.5, len(XS)), mode="markers",
                    marker=dict(size=8, color="rgba(0,0,0,0)"), customdata=hover,
                    hovertemplate="%{customdata}<extra></extra>")             # invisible: one hover point per row and time
    layout(fig, margin=dict(l=DRY_LABEL_W, r=DRY_R, t=4, b=4), hovermode="closest", hoverdistance=-1, dragmode=False,
           bargap=0)                                                 # hover: nearest point, so anywhere in a row works
    fig.update_xaxes(range=[XS.iloc[0], x_end], showticklabels=False, dtick=3 * 3600 * 1000, gridcolor="#eef0f3",
                     zeroline=False, fixedrange=True, showspikes=True, spikemode="across", spikecolor="#8d99a6",
                     spikethickness=1, spikedash="solid")
    fig.update_yaxes(range=[0, n], tickvals=np.arange(n - 1, -1, -1) + 0.5, ticktext=labels, showgrid=False,
                     zeroline=False, ticks="", fixedrange=True, tickfont=dict(size=11, color="#3d4652"))
    return fig


def box(col, key: str, title: str, sub: str, fig: go.Figure):
    with col.container(key=f"box_{key}", height="stretch"):
        st.markdown(f'<div class="box-title">{title}</div><div class="box-sub">{sub}</div>', unsafe_allow_html=True)
        st.plotly_chart(fig, theme=None, config={"displayModeBar": False}, key=key, height="stretch")


def parts(*items: str) -> str:
    """Subtitle pieces joined by " · ", each kept on one line."""
    return " · ".join(f'<span class="nw">{t}</span>' for t in items)


def legend(*items: str) -> str:
    return f'<span class="legend" style="display:inline-flex;margin:0 0 0 8px;gap:12px">{"".join(items)}</span>'


_, n_onsets = onset_effect(dt)
day_keys = [f'<span><i class="line" style="background:{DAY_LINE[g]};height:{3 if g == dt else 2}px"></i>{LABEL[g]}</span>'
            for g in LABEL]
wet_key = f'<span><i class="swatch" style="background:rgba({BLUE[0]},{BLUE[1]},{BLUE[2]},.35)"></i>ถนนเปียก · {LABEL[dt]}</span>'

# left half: car traffic over the day (whole week) on top; below it, what happens around the moment the road turns
# wet and the model's effect. Right half: the roads that stay wet longest.
left, right = st.columns(2, gap="xxsmall")
with left.container(key="leftcol", gap="xxsmall"):
    box(st, "traffic", "รถยนต์ในภาพตลอดวัน",
        parts("รวมทุกกล้อง", "เฉลี่ย 30 นาที", "100% = ช่วงรถมากของแต่ละกล้อง") + legend(*day_keys, wet_key), traffic_chart())
    c1, c2 = st.columns(2, gap="xxsmall")
    box(c1, "onset", "รถยนต์ก่อน–หลังถนนเริ่มเปียก",
        parts("เทียบปกติของกล้องนั้น", f"{n_onsets} ครั้ง", "ทึบ = มีนัยสำคัญ"), onset_chart())
    box(c2, "effect", "รถยนต์ตอนถนนเปียก เทียบตอนแห้ง",
        parts("ผลจากโมเดล", "ทึบ = มีนัยสำคัญ", "กลวง = ยังสรุปไม่ได้"), effect_chart())   # interval meaning is in the hover
cam_wet_key = f'<span><i class="swatch" style="background:rgba({BLUE[0]},{BLUE[1]},{BLUE[2]},.35)"></i>ถนนหน้ากล้องเปียก</span>'
x_span = (XS.iloc[-1] + STEP - XS.iloc[0]).total_seconds()
time_scale = "".join(f'<span style="left:{100 * (x - XS.iloc[0]).total_seconds() / x_span:.2f}%">{x:%H:%M}</span>'
                     for x in XS[::18])                                  # 06:00, 09:00 ... 21:00, over the rows' time axis
with right.container(key="box_drying", height="stretch"):
    g_all = drying_rank()
    st.markdown('<div class="box-title">ถนนเปียกค้างนานแค่ไหน · เรียงจากนานสุด</div>'
                f'<div class="box-sub">เส้น = รถยนต์ของกล้องนั้น เฉลี่ย 30 นาที{legend(*day_keys, cam_wet_key)}</div>',
                unsafe_allow_html=True)
    found = place_search("q_dry", cams)
    g_show = g_all if found is None else g_all[g_all.index.isin(found)]
    with st.container(key="dry_scroll"):
        if len(g_show):
            st.markdown(f'<div class="tax">{time_scale}</div>', unsafe_allow_html=True)
            st.markdown(f"<style>.st-key-drying {{ min-height: {len(g_show) * DRY_ROW_H + 8}px; }}</style>",
                        unsafe_allow_html=True)
            st.plotly_chart(drying_chart(g_show), theme=None, config={"displayModeBar": False}, key="drying",
                            height="stretch")
        else:
            why = ("ไม่มีกล้องที่ถนนเปียกแล้วแห้งอย่างน้อย 2 ครั้ง" if g_all.empty else "ไม่พบสถานที่ที่ค้นหา" if not found else
                   f"กล้อง {', '.join(map(str, sorted(found)))} ไม่นับ เพราะภาพถนนดูเปียกเกิน {ALWAYS_WET:.0%} ของช่วงกลางวันทั้งสัปดาห์"
                   if found <= always_wet else
                   f"พบ {len(found)} กล้องที่ตรงกับคำค้น แต่ถนนเปียกแล้วแห้งไม่ถึง 2 ครั้ง ({LABEL[dt]})")
            st.markdown(f'<div class="box-sub">{why}</div>', unsafe_allow_html=True)
