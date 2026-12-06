"""Which buses could each camera be seeing? GTFS stops & headways vs. what the camera detected."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data_prep as dp
import shared as sh

P, S = sh.palette(), sh.scope()
radius_m = S.radius_m
cam_routes, cam_summary = sh.camera_routes(radius_m)
cr = cam_routes[cam_routes["camera_id"].isin(S.cams["camera_id"])]
cs = cam_summary[cam_summary["camera_id"].isin(S.cams["camera_id"])]

st.title("Timetable vs CCTV")
st.caption(f"Bus routes with a stop within **{radius_m} m** of a camera are its candidates (change the "
           "radius in the sidebar under *Housing & bus-route options*). Scheduled volume comes from GTFS "
           "headways, 06:00–21:00, both directions.")

if cs.empty:
    st.info("No CCTV cameras in the selected districts.")
    st.stop()

q = st.columns(4)
q[0].metric("Cameras with a stop in range", f"{(cs['candidate_routes'] > 0).sum()} / {len(cs)}", border=True)
q[1].metric("Candidate routes", f"{cr['route_id'].nunique():,}", border=True,
            help=f"Distinct routes passing at least one selected camera, of {len(S.T['routes'])}.")
q[2].metric("Median routes per camera", f"{cs['candidate_routes'].median():.0f}", border=True)
rho = cs["scheduled_per_day"].corr(cs["seen_per_100_snapshots"], method="spearman")
q[3].metric("Timetable vs. CCTV agreement", "—" if pd.isna(rho) else f"ρ = {rho:.2f}", border=True,
            help="Spearman rank correlation between scheduled buses near a camera and city buses it "
                 "detected per 100 snapshots.")

a, b = st.columns([3, 2], gap="large")
with a:
    st.markdown("**Scheduled buses nearby vs. buses the camera actually saw**")
    lab = pd.concat([cs.nlargest(3, "seen_per_100_snapshots"), cs.nlargest(2, "scheduled_per_day")]) \
        .drop_duplicates("camera_id")
    fig = go.Figure(go.Scatter(
        x=cs["scheduled_per_day"], y=cs["seen_per_100_snapshots"], mode="markers",
        marker=dict(size=10, color=P.BLUE, opacity=0.75, line=dict(color=P.SURFACE, width=2)),
        text=cs["label"].str.slice(0, 60),
        customdata=np.column_stack([cs["candidate_routes"], cs["city_buses_seen"], cs["camera_id"],
                                    cs["thai_name"].map(S.name_to_en)]),
        hovertemplate=("<b>%{text}</b><br>Camera %{customdata[2]} · %{customdata[3]}"
                       "<br>%{customdata[0]} candidate routes · %{x:,.0f} scheduled buses/day"
                       "<br>%{customdata[1]} city buses seen (%{y:.1f} per 100 snapshots)<extra></extra>")))
    fig.add_trace(go.Scatter(
        x=lab["scheduled_per_day"], y=lab["seen_per_100_snapshots"], mode="text",
        text=lab["camera_id"].map(lambda i: f"Cam {i}"), textposition="top center",
        textfont=dict(color=P.INK2, size=11), hoverinfo="skip"))
    fig.update_xaxes(title="Scheduled buses passing per day (routes stopping in range)", rangemode="tozero")
    fig.update_yaxes(title="City buses seen per 100 snapshots", rangemode="tozero")
    sh.style(fig, 400, legend=False)
    sh.show(fig)
    st.caption("Above the cloud: the camera sees more buses than the BMTA/TSB timetable explains (private "
               "joint-service routes aren't in this GTFS feed, or the view covers a busy junction). Near the "
               "floor: the camera likely faces away from the road those stops are on. 'Other vehicles' are "
               "excluded.")
with b:
    st.markdown("**Hour of day: timetable vs. CCTV**")
    sched = cr[[f"h{h}" for h in dp.CAPTURE_HOURS]].sum().to_numpy()
    seen_df = S.det[S.det["livery_group"] != dp.OTHER_VEHICLES]
    seen = seen_df[seen_df["hour"].between(6, 20)].groupby("hour").size() \
        .reindex(dp.CAPTURE_HOURS, fill_value=0).to_numpy()
    pct = lambda x: 100 * x / x.sum() if x.sum() else np.full(len(x), np.nan)
    ht = pd.DataFrame({"hour": [f"{h:02d}:00–{h + 1:02d}:00" for h in dp.CAPTURE_HOURS],
                       "sched": pct(sched), "seen": pct(seen), "n_seen": seen})
    ht["diff"] = ht["seen"] - ht["sched"]
    st.dataframe(
        ht[["hour", "sched", "seen", "diff", "n_seen"]], hide_index=True, width="stretch",
        height=35 * (len(ht) + 1) + 3,
        column_config={
            "hour": "Hour",
            "sched": st.column_config.NumberColumn(
                "Timetable (%)", format="%.1f", help="Share of the day's scheduled buses passing the cameras."),
            "seen": st.column_config.NumberColumn("CCTV (%)", format="%.1f",
                                                  help="Share of the day's city buses detected."),
            "diff": st.column_config.NumberColumn(
                "CCTV − timetable (pts)", format="%+.1f",
                help="Positive: cameras see a bigger share of buses in this hour than the timetable predicts."),
            "n_seen": st.column_config.NumberColumn("Buses seen", format="%d", help="Whole week, selected cameras."),
        })

st.subheader("Candidate routes for one camera")
cam_opts = cs.sort_values("city_buses_seen", ascending=False)
label_to_cam = dict(zip(cam_opts["label"].str.slice(0, 70) + " · " + cam_opts["thai_name"].map(S.name_to_en)
                        + " (cam " + cam_opts["camera_id"].astype(str) + ")", cam_opts["camera_id"]))
cam_id = label_to_cam[st.selectbox("Camera", list(label_to_cam))]
row_c = cs[cs["camera_id"] == cam_id].iloc[0]
rt = sh.route_table(cr[cr["camera_id"] == cam_id])
if rt.empty:
    st.caption(f"No bus stop within {radius_m} m of this camera. Try a larger radius.")
else:
    st.caption(f"{len(rt)} candidate routes · {row_c['scheduled_per_day']:,.0f} scheduled buses/day nearby · "
               f"{row_c['city_buses_seen']:,} city buses seen in {row_c['image_count']:,} snapshots.")
    st.dataframe(rt.drop(columns="cameras"), hide_index=True, width="stretch", column_config=sh.route_cols())
