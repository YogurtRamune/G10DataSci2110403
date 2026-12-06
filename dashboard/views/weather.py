"""Does the weather change what the CCTV cameras see? Camera-hour detections vs. hourly weather."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import data_prep as dp
import shared as sh

P, S = sh.palette(), sh.scope()
cams = S.cams
WX_DATES = sorted(S.WEATHER["date"].unique())

st.title("Weather vs CCTV")
st.subheader("Does the weather change what the CCTV cameras see?")
st.caption("Every CCTV capture hour (06:00–21:00, 25–31 Aug 2026) is matched to the weather at that camera in "
           "the same hour (Open-Meteo hourly). Vehicles detected are compared with what the **same camera "
           "usually sees at that hour on that kind of day** (weekday or weekend), so rush hours and busy "
           "junctions can't pose as weather effects. Follows the sidebar's district and livery filters.")

ch = sh.camera_hours(tuple(S.liveries))
ch = ch[ch["camera_id"].isin(cams["camera_id"])]
if ch.empty or ch["n"].sum() == 0:
    st.info("No CCTV detections for the selected districts and vehicle liveries.")
    st.stop()

rate = lambda g: 100 * g["n"].sum() / g["snaps"].sum()
conf = lambda g: g["conf_sum"].sum() / g["n"].sum() if g["n"].sum() else np.nan
wet_fx = dp.weather_effect(ch, "rain_mm", [1, sh.INF], ["Rain ≥ 1 mm"])
wet, dry = ch[ch["rain_mm"] >= 1], ch[ch["rain_mm"] == 0]
rain_share = ch.groupby("hour")["rain_mm"].apply(lambda s: (s >= 1).mean())
wettest = rain_share[rain_share >= rain_share.max() / 2].index if rain_share.max() > 0 else []
wkd, wke = rate(ch[~ch["weekend"]]), rate(ch[ch["weekend"]])
weekend_chg = wke / wkd - 1 if wkd else np.nan

q = st.columns(4)
if len(wet_fx):
    fx = wet_fx.iloc[0]
    q[0].metric("Vehicles seen in rain vs usual", f"{fx['index'] - 100:+.0f}%",
                delta=f"95% range {fx['lo'] - 100:+.0f}% to {fx['hi'] - 100:+.0f}%", delta_color="off",
                border=True, help=f"{fx['hours']:,} camera-hours with ≥ 1 mm of rain. 0% = exactly what the same "
                                  "camera usually sees at that hour on that kind of day.")
else:
    q[0].metric("Vehicles seen in rain vs usual", "—", border=True,
                help="Too few rainy camera-hours (≥ 1 mm) in this selection.")
q[1].metric("Detector confidence, dry → rain", f"{conf(dry):.2f} → {conf(wet):.2f}", border=True,
            help="Mean YOLO confidence of detected vehicles. A drop in rain would mean wet, blurry images are "
                 "harder to read.")
q[2].metric("Rainiest capture hours", f"{min(wettest):02d}:00–{max(wettest) + 1:02d}:00" if len(wettest) else "—",
            border=True, help="Hours of day when the most camera-hours had ≥ 1 mm of rain.")
q[3].metric("Weekend vs weekday", f"{weekend_chg:+.0%}", border=True,
            help=f"Vehicles per 100 snapshots: weekdays {wkd:.1f}, weekend {wke:.1f}.")

if len(wet_fx):
    moved = fx["lo"] > 100 or fx["hi"] < 100
    st.info(("**Rain doesn't measurably change what the cameras count.** " if not moved else
             f"**Rain {'raises' if fx['index'] > 100 else 'lowers'} what the cameras count.** ")
            + f"In hours with ≥ 1 mm of rain the cameras saw **{fx['index'] - 100:+.0f}%** vehicles vs usual "
              f"(95% range {fx['lo'] - 100:+.0f}% to {fx['hi'] - 100:+.0f}%), and detector confidence stayed at "
              f"{conf(wet):.2f} (dry: {conf(dry):.2f}). The bigger swing is the weekend: **{weekend_chg:+.0%}** "
              "vehicles per snapshot. Raw counts can mislead: rain falls mostly around midday, while traffic "
              "peaks in the evening rush.", icon="🌧️")

w1, w2 = st.columns([2, 3])
wx_name = w1.selectbox("Weather measure", list(sh.WX_MEASURES))
wx_day = lambda d: d if d == "Whole week" else pd.Timestamp(d).strftime("%a %d %b")
wx_period = w2.select_slider("Map period", ["Whole week"] + WX_DATES, format_func=wx_day)
wx_col, wx_fmt, wx_hourly, _, _ = sh.WX_MEASURES[wx_name]
unit = sh.WX_UNITS[wx_name]

a, b = st.columns([2, 3], gap="large")
with a:
    st.markdown(f"**Vehicles seen vs usual, by {wx_name.lower()} in that hour**")
    fx = sh.weather_effect(ch, wx_name)
    if fx.empty:
        st.caption("Not enough camera-hours in this selection.")
    else:
        fig = go.Figure(go.Scatter(
            x=fx["band"].astype(str), y=fx["index"] - 100, mode="markers",
            marker=dict(size=12, color=P.BLUE, line=dict(color=P.SURFACE, width=2)),
            error_y=dict(type="data", symmetric=False, array=fx["hi"] - fx["index"],
                         arrayminus=fx["index"] - fx["lo"], color=P.BLUE, thickness=2, width=6),
            customdata=np.column_stack([fx["lo"] - 100, fx["hi"] - 100, fx["hours"], fx["detections"], fx["conf"]]),
            hovertemplate=("<b>%{x}</b><br>Vehicles vs usual: %{y:+.1f}%"
                           "<br>95% range: %{customdata[0]:+.1f}% to %{customdata[1]:+.1f}%"
                           "<br>%{customdata[2]:,} camera-hours · %{customdata[3]:,} vehicles"
                           "<br>Detector confidence: %{customdata[4]:.2f}<extra></extra>")))
        fig.add_hline(y=0, line=dict(color=P.AXIS, width=1))
        lim = max(15, np.ceil(max((fx["hi"] - 100).abs().max(), (fx["lo"] - 100).abs().max()) / 5) * 5)
        fig.update_yaxes(title="Vehicles seen vs usual (%)", range=[-lim, lim], ticksuffix="%", zeroline=False)
        fig.update_xaxes(showgrid=False, tickfont=dict(color=P.INK))
        sh.style(fig, 420, legend=False)
        sh.show(fig)
        st.caption("0% = what the same camera usually sees at that hour on that kind of day. Bars span the 95% "
                   "range (bootstrap over cameras); a range that crosses 0 means no measurable effect. Bands "
                   "with < 30 camera-hours are hidden.")
with b:
    wx = cams.merge(sh.weather_summary(None if wx_period == "Whole week" else wx_period), on="camera_id")
    per = ch if wx_period == "Whole week" else ch[ch["date"] == wx_period]
    seen = per.groupby("camera_id").apply(rate, include_groups=False).rename("seen")
    wx = wx.merge(seen, left_on="camera_id", right_index=True, how="left")
    st.markdown(f"**{sh.WX_PERIOD_LABEL[wx_name]} at each camera · "
                f"{'whole week' if wx_period == 'Whole week' else wx_day(wx_period)}**")
    fig = go.Figure(go.Scattermap(
        lat=wx["latitude"], lon=wx["longitude"], mode="markers",
        marker=dict(size=13, color=wx[wx_col], colorscale=P.WX_SEQ, opacity=0.95, showscale=True,
                    colorbar=dict(title=dict(text="", side="right"), thickness=10, len=0.6,
                                  tickfont=dict(color=P.INK2), outlinewidth=0)),
        name=wx_name, text=wx["label"].str.slice(0, 60),
        customdata=np.column_stack([wx["thai_name"].map(S.name_to_en), wx["seen"], wx["temp_mean"],
                                    wx["rain_mm"], wx["rain_hours"], wx["wind_mean"], wx["gust_max"]]),
        hovertemplate=("<b>%{text}</b><br>%{customdata[0]}<br>"
                       "<b>Vehicles seen: %{customdata[1]:.1f} per 100 snapshots</b><br>"
                       "Rain: %{customdata[3]:.1f} mm over %{customdata[4]} h<br>"
                       "Temperature: avg %{customdata[2]:.1f} °C<br>"
                       "Wind: avg %{customdata[5]:.1f} km/h, gust %{customdata[6]:.0f} km/h"
                       f"<extra>{wx_day(wx_period)}</extra>")))
    sh.style_map(fig, 420, dict(lat=wx["latitude"].mean(), lon=wx["longitude"].mean()), 9.6)
    sh.show(fig)
    st.caption("Each dot is a camera. Hover to compare its weather with the vehicles it saw.")


def paired(x, wx_y, det_y, wx_title, x_title, shade_weekend=False):
    """Weather (top) and CCTV vehicles (bottom) on a shared x-axis: two panels, not two y-scales."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.14,
                        subplot_titles=[wx_title, "CCTV: vehicles seen per 100 snapshots"])
    fig.add_trace(go.Bar(x=x, y=wx_y, marker_color=P.ORANGE, name=wx_name,
                         hovertemplate="<b>%{x}</b><br>%{y:.1f} " + unit + "<extra></extra>"), 1, 1)
    fig.add_trace(go.Bar(x=x, y=det_y, marker_color=P.BLUE, name="Vehicles seen",
                         hovertemplate="<b>%{x}</b><br>%{y:.1f} per 100 snapshots<extra></extra>"), 2, 1)
    if shade_weekend:
        for i, d in enumerate(WX_DATES):
            if pd.Timestamp(d).dayofweek >= 5:
                for r in (1, 2):
                    fig.add_vrect(x0=i - 0.5, x1=i + 0.5, fillcolor=P.GRID, opacity=0.6, line_width=0,
                                  layer="below", row=r, col=1)
    fig.update_yaxes(rangemode="tozero")
    fig.update_xaxes(showgrid=False, tickfont=dict(color=P.INK))
    fig.update_xaxes(title=x_title, row=2, col=1)
    fig.update_annotations(font=dict(color=P.INK, size=12), x=0, xanchor="left")
    fig.update_layout(bargap=0.3)
    sh.style(fig, 440, legend=False)
    fig.update_layout(margin_t=28)
    return fig


c, d = st.columns(2, gap="large")
with c:
    st.markdown("**Through the day**")
    by_h = ch.groupby("hour")
    sh.show(paired([f"{h:02d}:00" for h in by_h.size().index], by_h[wx_hourly].mean(),
                   by_h.apply(rate, include_groups=False), f"{wx_name} ({unit}, average per camera-hour)",
                   "Hour the snapshot was taken"))
    st.caption("Rain arrives mostly late morning to mid-afternoon; the camera peak is the evening rush. That "
               "timing gap is why raw counts are compared hour-for-hour.")
with d:
    st.markdown("**Day by day** (weekend shaded)")
    wx_daily = [cams.merge(sh.weather_summary(dd), on="camera_id")[wx_col].mean() for dd in WX_DATES]
    det_daily = [rate(ch[ch["date"] == dd]) for dd in WX_DATES]
    sh.show(paired([wx_day(dd) for dd in WX_DATES], wx_daily, det_daily,
                   f"{sh.WX_PERIOD_LABEL[wx_name]}, average per camera", "", shade_weekend=True))
    st.caption("Compare the wettest day with the weekend: the weekend drop is larger than anything the rain does.")
