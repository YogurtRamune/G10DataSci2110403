"""Graph-based bus tracking: link sightings of the same bus across cameras along shared routes."""
from datetime import date

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import shared as sh

P, S = sh.palette(), sh.scope()
C = sh.bt_core()
cam_idx = S.CAMS.set_index("camera_id")

st.title("Bus tracking")
st.caption("Each city-bus detection is linked to an earlier sighting of the same livery when a shared route "
           "connects the two cameras and the implied speed is plausible; unlinked detections start a new bus. "
           "That turns raw detections into an estimate of unique buses on the road. Uses every camera "
           "(buses cross district lines) and the sidebar's livery filter.")

if not S.bus_codes:
    st.info("Select at least one bus livery in the sidebar (\"Other vehicles\" are not buses).")
    st.stop()

ts = C["bus_det"]["ts"]
min_d, max_d = ts.min().date(), ts.max().date()
c1, c2, c3, c4 = st.columns(4)
start_date = c1.date_input("Start date", value=date(2026, 8, 26), min_value=min_d, max_value=max_d)
end_date = c2.date_input("End date", value=date(2026, 8, 26), min_value=min_d, max_value=max_d)
start_hour, end_hour = c3.slider("Hours", 0, 23, (6, 21))
with c4.popover("Tracker parameters", width="stretch"):
    min_bus_conf = st.slider("Min bus confidence", 0.0, 0.95, 0.50, 0.05)
    min_color_conf = st.slider("Min colour confidence", 0.0, 0.95, 0.40, 0.05)
    v_range = st.slider("Feasible speed (km/h)", 2, 80, (4, 60))
    max_hops = st.slider("Max graph hops", 1, 15, 8)
    min_link_prob = st.slider("Min link probability", 0.10, 0.90, 0.35, 0.05)
    require_route_color = st.toggle("Require route colour match", value=True,
                                    help="Tracks only follow routes whose expected colours include the "
                                         "detected livery.")
if (start_date, start_hour) >= (end_date, end_hour):
    st.error("The end of the window must be after its start.")
    st.stop()
start_iso, end_iso = f"{start_date} {start_hour:02d}:00", f"{end_date} {end_hour:02d}:00"

track_det, bus_tracks = sh.tracker(
    start_iso=start_iso, end_iso=end_iso, selected_colors=tuple(S.bus_codes), min_bus_conf=min_bus_conf,
    min_color_conf=min_color_conf, v_min_kmh=float(v_range[0]), v_max_kmh=float(v_range[1]),
    max_hops=max_hops, require_route_color=require_route_color, min_link_prob=min_link_prob)
if bus_tracks.empty:
    st.warning("No bus detections match this window and these filters.")
    st.stop()
bus_tracks["label"] = bus_tracks["color"].map(sh.CODE_TO_LABEL)
track_det["label"] = track_det["color"].map(sh.CODE_TO_LABEL)

n_det, n_trk = len(track_det), len(bus_tracks)
n_multi = int((bus_tracks["n_cameras"] >= 2).sum())
k = st.columns(4)
k[0].metric("Bus detections in window", f"{n_det:,}", border=True)
k[1].metric("Estimated unique buses", f"{n_trk:,}", f"{100 * (1 - n_trk / n_det):.0f}% fewer than detections",
            delta_color="off", border=True,
            help="Detections linked to the same bus (same camera a few minutes apart, or a later camera "
                 "along a shared route) count once.")
k[2].metric("Followed across 2+ cameras", f"{n_multi:,}", f"{100 * n_multi / n_trk:.0f}% of buses",
            delta_color="off", border=True)
rl = track_det[track_det["link_type"] == "route"]
k[3].metric("Median speed between cameras", "—" if rl.empty else f"{rl['speed_kmh'].median():.0f} km/h",
            border=True, help="Route distance between linked cameras ÷ time between sightings.")

a, b = st.columns([3, 2], gap="large")
with a:
    st.subheader("Unique buses on the road, by hour")
    rows = [{"hour": h, "label": r.label} for r in bus_tracks.itertuples()
            for h in pd.date_range(r.first_seen.floor("h"), r.last_seen.floor("h"), freq="h")]
    hourly = pd.DataFrame(rows).groupby(["hour", "label"]).size().rename("buses").reset_index()
    fig = px.bar(hourly, x="hour", y="buses", color="label", color_discrete_map=P.LIVERY_COLORS,
                 category_orders={"label": list(sh.CODE_TO_LABEL.values())},
                 labels={"hour": "", "buses": "Buses active", "label": ""})
    fig.update_traces(marker_line_color=P.SURFACE, marker_line_width=1,
                      hovertemplate="%{x|%a %H:00}<br>%{fullData.name}: %{y}<extra></extra>")
    fig.update_layout(bargap=0.15, legend_traceorder="normal")
    sh.style(fig, 400)
    sh.show(fig)
    st.caption("A bus counts in every hour between its first and last sighting.")
with b:
    st.subheader("By livery")
    tbl = (bus_tracks.groupby("label")
           .agg(buses=("track_id", "count"), multi=("n_cameras", lambda s: int((s >= 2).sum())))
           .join(track_det.groupby("label").size().rename("detections"))
           .sort_values("buses", ascending=False).reset_index())
    tbl["reid"] = 100 * (1 - tbl["buses"] / tbl["detections"])
    tbl["share"] = 100 * tbl["buses"] / n_trk
    st.dataframe(tbl[["label", "detections", "buses", "reid", "multi", "share"]], hide_index=True, width="stretch",
                 column_config={
                     "label": "Livery", "detections": "Detections", "buses": "Est. unique buses",
                     "reid": st.column_config.NumberColumn("Merged", format="%.0f%%",
                                                           help="Detections that were repeat sightings."),
                     "multi": "2+ cameras",
                     "share": st.column_config.NumberColumn("Fleet share", format="%.1f%%")})
    lc = track_det["link_type"].value_counts()
    st.caption(f"Links in this window: **{lc.get('route', 0):,}** cross-camera along a route, "
               f"**{lc.get('same_cam', 0):,}** same camera (bus waiting at a stop or in traffic), "
               f"**{lc.get('new', 0):,}** first sightings.")

st.divider()
st.subheader("Tracked buses on the map")
multi = bus_tracks[bus_tracks["n_cameras"] >= 2].sort_values(["n_cameras", "n_detections", "route_dist_m"],
                                                             ascending=False)
if multi.empty:
    st.caption("No bus was followed across two or more cameras in this window.")
else:
    t1, t2, t3 = st.columns([1, 2, 1])
    top_n = t1.slider("Tracks to draw", 1, max(2, min(60, len(multi))), min(30, len(multi)))
    opts = ["All of the top tracks"] + [
        f"Track {r.track_id} · {r.label} · {r.n_cameras} cams · {r.likely_routes or 'route n/a'}"
        for r in multi.head(60).itertuples()]
    pick = t2.selectbox("Inspect one track", opts)
    sel_tid = None if pick == opts[0] else int(pick.split()[1])
    t3.download_button("Download tracks (CSV)", bus_tracks.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"bus_tracks_{start_date}_{end_date}.csv", mime="text/csv", width="stretch")

    fig = go.Figure()
    ge = C["graph_edges"]
    lat, lon = [], []
    for r in ge.itertuples():
        lat += [cam_idx.at[r.u, "latitude"], cam_idx.at[r.v, "latitude"], None]
        lon += [cam_idx.at[r.u, "longitude"], cam_idx.at[r.v, "longitude"], None]
    fig.add_trace(go.Scattermap(lat=lat, lon=lon, mode="lines", name="Camera links",
                                line=dict(width=1, color=P.AXIS), hoverinfo="skip"))
    fig.add_trace(go.Scattermap(
        lat=S.CAMS["latitude"], lon=S.CAMS["longitude"], mode="markers", name="CCTV cameras",
        marker=dict(size=6, color=P.OTHER_GRAY), text=S.CAMS["label"].str.slice(0, 60),
        customdata=S.CAMS[["camera_id"]], hovertemplate="<b>%{text}</b><br>Camera %{customdata[0]}<extra></extra>"))
    draw = multi[multi["track_id"] == sel_tid] if sel_tid is not None else multi.head(top_n)
    for r in draw.itertuples():
        g = track_det[track_det["track_id"] == r.track_id]
        fig.add_trace(go.Scattermap(
            lat=g["cam"].map(cam_idx["latitude"]), lon=g["cam"].map(cam_idx["longitude"]), mode="lines+markers",
            name=f"Track {r.track_id} ({r.label}, {r.n_cameras} cams)",
            line=dict(width=4.5 if sel_tid is not None else 2.5, color=P.CODE_COLORS[r.color]),
            marker=dict(size=12 if sel_tid is not None else 8, color=P.CODE_COLORS[r.color]),
            customdata=np.column_stack([g["cam"], g["cam"].map(S.cam_name), g["ts"].dt.strftime("%H:%M"),
                                        g["link_prob"].fillna(1.0), g["speed_kmh"].fillna(0.0),
                                        g["routes"].replace("", "–")]),
            hovertemplate=(f"<b>Track {r.track_id}</b> · {r.label}<br>"
                           "Camera %{customdata[0]}: %{customdata[1]}<br>"
                           "%{customdata[2]} · link probability %{customdata[3]:.2f}<br>"
                           "%{customdata[4]:.0f} km/h · routes: %{customdata[5]}<extra></extra>")))
    if sel_tid is not None:
        g = track_det[track_det["track_id"] == sel_tid]["cam"]
        center, zoom = dict(lat=g.map(cam_idx["latitude"]).mean(), lon=g.map(cam_idx["longitude"]).mean()), 12.2
    else:
        center, zoom = dict(lat=S.CAMS["latitude"].mean(), lon=S.CAMS["longitude"].mean()), 11.0
    sh.style_map(fig, 580, center, zoom, legend=sel_tid is not None)
    sh.show(fig)

    if sel_tid is not None:
        st.markdown(f"**Sightings of track {sel_tid}, step by step**")
        steps = track_det[track_det["track_id"] == sel_tid].assign(location=lambda d: d["cam"].map(S.cam_name))
        st.dataframe(steps[["ts", "cam", "location", "label", "link_type", "link_prob", "from_cam", "gap_min",
                            "route_dist_m", "speed_kmh", "hops", "via_path", "routes"]],
                     hide_index=True, width="stretch")

if not rl.empty:
    d1, d2 = st.columns(2, gap="large")
    with d1:
        st.subheader("Implied speed between cameras")
        fig = px.histogram(rl, x="speed_kmh", nbins=24, color="label", color_discrete_map=P.LIVERY_COLORS,
                           category_orders={"label": list(sh.CODE_TO_LABEL.values())},
                           labels={"speed_kmh": "Speed (km/h)", "label": ""})
        fig.update_traces(marker_line_color=P.SURFACE, marker_line_width=1)
        fig.update_yaxes(title="Camera-to-camera links")
        fig.update_layout(bargap=0.05, legend_traceorder="normal")
        sh.style(fig, 340)
        sh.show(fig)
        st.caption(f"Median {rl['speed_kmh'].median():.1f} km/h, typical of Bangkok bus traffic.")
    with d2:
        st.subheader("How confident is each link?")
        fig = go.Figure(go.Histogram(x=rl["link_prob"], nbinsx=20, marker_color=P.BLUE,
                                     marker_line_color=P.SURFACE, marker_line_width=1,
                                     hovertemplate="p ≈ %{x}<br>%{y} links<extra></extra>"))
        fig.update_xaxes(title="Link probability")
        fig.update_yaxes(title="Camera-to-camera links")
        fig.update_layout(bargap=0.05)
        sh.style(fig, 340, legend=False)
        sh.show(fig)
        st.caption(f"Median {rl['link_prob'].median():.2f}. Links below the minimum set in "
                   "*Tracker parameters* start a new bus instead.")

with st.expander(f"Multi-camera tracks ({len(multi):,})"):
    st.dataframe(multi[["track_id", "label", "n_cameras", "n_detections", "first_seen", "last_seen", "duration_min",
                        "camera_path", "route_dist_m", "avg_speed_kmh", "mean_link_prob", "likely_routes"]].head(50),
                 hide_index=True, width="stretch")
