"""How many buses, which liveries, and do they match the scheduled routes passing each camera?"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import shared as sh

P, S = sh.palette(), sh.scope()
C = sh.bt_core()

st.title("Bus colours vs routes")
st.caption("City-bus detections (trucks, vans and coaches excluded) compared with the liveries of BMTA/TSB "
           "routes passing within 50 m of each camera, using route colours scraped from bmta.co.th. "
           "Follows the sidebar's district and livery filters.")

if not S.bus_codes:
    st.info("Select at least one bus livery in the sidebar (\"Other vehicles\" are not buses).")
    st.stop()
bd = C["bus_det"]
bd = bd[bd["color"].isin(S.bus_codes) & bd["cctv_id"].isin(S.cams["camera_id"])].copy()
if bd.empty:
    st.info("No city-bus detections for the current filters.")
    st.stop()
bd["label"] = bd["color"].map(sh.CODE_TO_LABEL)

summ = (bd.groupby(["color", "label"])
        .agg(detections=("file", "count"), cameras=("cctv_id", "nunique"),
             bus_conf=("is_bus_confidence", "mean"), color_conf=("color_confidence", "mean"),
             match=("matches_route_color", "mean"))
        .reset_index().sort_values("detections", ascending=False))
summ["share"] = 100 * summ["detections"] / summ["detections"].sum()
summ["match"] *= 100

k = st.columns(4)
k[0].metric("City-bus detections", f"{len(bd):,}", border=True, help="Whole week, selected cameras.")
k[1].metric("Cameras that saw a bus", f"{bd['cctv_id'].nunique()} / {len(S.cams)}", border=True)
k[2].metric("Match a passing route's colour", f"{100 * bd['matches_route_color'].mean():.1f}%", border=True,
            help="Share of detections whose livery is used by a scheduled route within 50 m of that camera.")
k[3].metric("Most common livery", summ.iloc[0]["label"].split(" · ")[0], f"{summ.iloc[0]['share']:.0f}% of buses",
            delta_color="off", border=True, help=summ.iloc[0]["label"])

a, b = st.columns(2, gap="large")
for col, (title, x, xtitle, hover) in zip((a, b), [
    ("Detections by livery", "detections", "Detections (7 days)",
     "<b>%{y}</b><br>%{x:,} detections (%{customdata[0]:.1f}%) at %{customdata[1]} cameras<extra></extra>"),
    ("Agreement with the routes passing the camera", "match", "Matches a passing route's colour (%)",
     "<b>%{y}</b><br>%{x:.1f}% match · %{customdata[2]:,} detections<extra></extra>"),
]):
    with col:
        st.subheader(title)
        fig = go.Figure(go.Bar(
            x=summ[x], y=summ["label"], orientation="h", marker_color=[P.CODE_COLORS[c] for c in summ["color"]],
            customdata=summ[["share", "cameras", "detections"]], hovertemplate=hover))
        fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=P.INK))
        fig.update_xaxes(title=xtitle, range=[0, 105] if x == "match" else None)
        fig.update_layout(bargap=0.3)
        sh.style(fig, 40 * len(summ) + 90, legend=False)
        sh.show(fig)

core = summ[summ["match"] >= 90]
odd = summ[summ["match"] < 90].sort_values("match")
pct = lambda d: ", ".join(f"{r.label} {r.match:.0f}%" for r in d.itertuples())
st.info((f"**Core liveries match the timetable:** {pct(core)} almost always appear where a scheduled route of "
         "that colour passes. " if len(core) else "")
        + (f"**Rarely matching:** {pct(odd)}. These point to ad-wrapped buses, private joint-service buses not in "
           "the BMTA catalogue, or yellow/orange colour confusion in the classifier." if len(odd) else ""),
        icon="🎯")

# ---- majority livery per camera + routes vs detections
cam_routes = C["cam_routes"]
cnt = (cam_routes.groupby("camera_id")
       .agg(n_routes=("route_short_name", "nunique"),
            n_bmta=("agency_id", lambda s: int((s == "BMTA").sum())),
            n_tsb=("agency_id", lambda s: int((s == "TSB").sum())),
            avg_progress_pct=("route_progress", lambda s: float(s.mean() * 100)))
       .reset_index())
per = bd.groupby(["cctv_id", "color"]).agg(n=("file", "count"), conf=("color_confidence", "mean")).reset_index()
per["total"] = per.groupby("cctv_id")["n"].transform("sum")
maj = (per.sort_values(["cctv_id", "n", "conf"], ascending=[True, False, False])
       .drop_duplicates("cctv_id").rename(columns={"cctv_id": "camera_id", "color": "majority"}))
maj["majority_pct"] = 100 * maj["n"] / maj["total"]
corr = (S.cams[["camera_id", "label", "thai_name", "latitude", "longitude", "image_count"]]
        .merge(cnt, on="camera_id", how="left")
        .merge(maj[["camera_id", "majority", "n", "total", "majority_pct"]], on="camera_id", how="left"))
corr[["n_routes", "n_bmta", "n_tsb", "total"]] = corr[["n_routes", "n_bmta", "n_tsb", "total"]].fillna(0).astype(int)
corr["per_100"] = (100 * corr["total"] / corr["image_count"]).round(1)
corr["district"] = corr["thai_name"].map(S.name_to_en)

m1, m2 = st.columns([5, 4], gap="large")
with m1:
    st.subheader("Majority livery at each camera")
    fig = go.Figure()
    seen = corr.dropna(subset=["majority"])
    for code in [c for c in sh.CODE_TO_LABEL if c in set(seen["majority"])]:
        sub = seen[seen["majority"] == code]
        fig.add_trace(go.Scattermap(
            lat=sub["latitude"], lon=sub["longitude"], mode="markers", name=sh.CODE_TO_LABEL[code],
            marker=dict(size=np.clip(9 + np.sqrt(sub["total"]) * 1.9, 9, 25), color=P.CODE_COLORS[code],
                        opacity=0.9),
            text=sub["label"].str.slice(0, 60),
            customdata=np.column_stack([sub["camera_id"], sub["n"], sub["total"], sub["majority_pct"],
                                        sub["district"]]),
            hovertemplate=("<b>%{text}</b><br>Camera %{customdata[0]} · %{customdata[4]}<br>"
                           f"Majority: {sh.CODE_TO_LABEL[code]}<br>"
                           "%{customdata[1]} of %{customdata[2]} buses (%{customdata[3]:.0f}%)<extra></extra>")))
    sh.style_map(fig, 480, dict(lat=S.cams["latitude"].mean(), lon=S.cams["longitude"].mean()), 10.6,
                 legend=True)
    sh.show(fig)
    st.caption("Dot size = buses detected over the week.")
with m2:
    has = corr[corr["total"] > 0].assign(majority_label=lambda d: d["majority"].map(sh.CODE_TO_LABEL),
                                         name=lambda d: d["label"].str.slice(0, 60))
    r = has["n_routes"].corr(has["total"]) if len(has) > 2 else np.nan
    st.subheader("More routes, more buses?")
    fig = px.scatter(has, x="n_routes", y="total", color="majority_label", color_discrete_map=P.LIVERY_COLORS,
                     category_orders={"majority_label": list(sh.CODE_TO_LABEL.values())}, hover_name="name",
                     custom_data=["camera_id", "n_bmta", "n_tsb", "per_100"],
                     labels={"n_routes": "Scheduled routes passing within 50 m", "total": "Buses detected (7 days)",
                             "majority_label": ""})
    fig.update_traces(marker=dict(size=11, opacity=0.85, line=dict(color=P.SURFACE, width=2)),
                      hovertemplate=("<b>%{hovertext}</b><br>Camera %{customdata[0]}<br>"
                                     "%{x} routes (BMTA %{customdata[1]}, TSB %{customdata[2]})<br>"
                                     "%{y:,} buses · %{customdata[3]} per 100 snapshots<extra></extra>"))
    sh.style(fig, 480)
    sh.show(fig)
    st.caption(f"Pearson r = {r:.2f} across cameras that saw a bus. Colour = the camera's majority livery."
               if pd.notna(r) else "Too few cameras for a correlation.")

with st.expander("Busiest CCTV corridors"):
    st.dataframe(
        corr.sort_values("total", ascending=False).head(15)[
            ["camera_id", "label", "district", "n_routes", "n_bmta", "n_tsb", "avg_progress_pct", "total",
             "per_100", "majority"]].assign(majority=lambda d: d["majority"].map(sh.CODE_TO_LABEL)),
        hide_index=True, width="stretch",
        column_config={"camera_id": "Camera", "label": "Location", "district": "District",
                       "n_routes": "Routes ≤ 50 m", "n_bmta": "BMTA", "n_tsb": "TSB",
                       "avg_progress_pct": st.column_config.NumberColumn("Avg. position on route (%)", format="%.0f"),
                       "total": "Buses (7 days)",
                       "per_100": st.column_config.NumberColumn("Per 100 snapshots", format="%.1f"),
                       "majority": "Majority livery"})
