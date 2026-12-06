"""CCTV cameras matched to the GTFS city-bus routes that pass them, and where along each route they sit."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import bus_track_prep as bt
import shared as sh

P, S = sh.palette(), sh.scope()
C = sh.bt_core()
crc = C["cctv_route_colors"]
cam_idx = S.CAMS.set_index("camera_id")

st.title("Camera ↔ route mapping")
st.caption("Each camera is matched to the BMTA/TSB route shapes passing within a set distance; *position on "
           "route* is how far along the route the camera sits (0 = first stop, 1 = last). Uses every camera.")

f1, f2, f3, f4 = st.columns([1, 1.2, 1.6, 1])
dist_thr = f1.slider("Max camera-to-route distance (m)", 10, 50, 50, 5)
agencies = sorted(crc["agency_id"].dropna().unique())
sel_ag = f2.multiselect("Operators", agencies, default=agencies)
cam_opts = ["All cameras"] + [f"{c} · {S.cam_name[c]}" for c in sorted(S.CAMS["camera_id"])]
pick = f3.selectbox("Focus camera (draws its routes)", cam_opts)
sel_cam = None if pick == cam_opts[0] else int(pick.split(" · ")[0])
has_shapes = bt.SHAPES_CSV.exists()
show_lines = f4.toggle("Overlay route lines", value=False, disabled=not has_shapes,
                       help="Draws downsampled GTFS route shapes." if has_shapes else
                            f"Needs {bt.SHAPES_CSV.relative_to(bt.ROOT).as_posix()} (GTFS shapes), which is "
                            "not in the repo. Add it to enable route lines.")

filt = crc[(crc["dist_m"] <= dist_thr) & crc["agency_id"].isin(sel_ag)]
dedup = bt.dedup_camera_routes(filt)


def fmt_routes(g: pd.DataFrame, max_items: int = 15) -> str:
    items = [f"{r.route_short_name} ({r.agency_id}, {r.route_progress * 100:.0f}%)" for r in g.itertuples()]
    lines = [", ".join(items[:max_items][i: i + 3]) for i in range(0, min(len(items), max_items), 3)]
    if len(items) > max_items:
        lines.append(f"… +{len(items) - max_items} more")
    return "<br>  ".join(lines)


def collect(series: pd.Series) -> str:
    cols = {c.strip() for v in series.dropna() for c in str(v).split(",") if c.strip()}
    return ", ".join(sorted(cols)) or "none"


rows = [{"camera_id": int(cid), "n_routes": len(g), "n_bmta": int((g["agency_id"] == "BMTA").sum()),
         "n_tsb": int((g["agency_id"] == "TSB").sum()), "progress": float(g["route_progress"].mean() * 100),
         "colors": collect(g["possible_bus_colors"]), "routes": fmt_routes(g)}
        for cid, g in dedup.groupby("camera_id")]
cm = S.CAMS[["camera_id", "label", "latitude", "longitude"]].merge(
    pd.DataFrame(rows, columns=["camera_id", "n_routes", "n_bmta", "n_tsb", "progress", "colors", "routes"]),
    on="camera_id", how="left")
cm[["n_routes", "n_bmta", "n_tsb"]] = cm[["n_routes", "n_bmta", "n_tsb"]].fillna(0).astype(int)
cm["colors"] = cm["colors"].fillna("none")
cm["routes"] = cm["routes"].fillna(f"none within {dist_thr} m")

k = st.columns(3)
k[0].metric("Cameras on a bus route", f"{(cm['n_routes'] > 0).sum()} / {len(cm)}", border=True)
k[1].metric("Distinct routes passing a camera", f"{filt['route_short_name'].nunique():,}", border=True)
k[2].metric("Median routes per camera", f"{cm.loc[cm['n_routes'] > 0, 'n_routes'].median():.0f}", border=True)

fig = go.Figure()
if (show_lines or sel_cam is not None) and has_shapes:
    shapes = sh.route_shapes(tuple(sorted(filt["shape_id"].dropna().unique())))

    def polyline(df):
        lat, lon = [], []
        for _, g in df.groupby("shape_id", sort=False):
            lat += g["shape_pt_lat"].tolist() + [None]
            lon += g["shape_pt_lon"].tolist() + [None]
        return lat, lon

    if show_lines:
        lat, lon = polyline(shapes)
        fig.add_trace(go.Scattermap(lat=lat, lon=lon, mode="lines", name="City bus routes",
                                    line=dict(width=1.4, color=P.BLUE), opacity=0.25, hoverinfo="skip"))
    if sel_cam is not None:
        sids = set(filt.loc[filt["camera_id"] == sel_cam, "shape_id"].dropna())
        lat, lon = polyline(shapes[shapes["shape_id"].isin(sids)])
        if lat:
            fig.add_trace(go.Scattermap(lat=lat, lon=lon, mode="lines", name=f"Camera {sel_cam}'s routes",
                                        line=dict(width=3, color=P.ORANGE), opacity=0.85, hoverinfo="skip"))
fig.add_trace(go.Scattermap(
    lat=cm["latitude"], lon=cm["longitude"], mode="markers", name="CCTV cameras",
    marker=dict(size=np.clip(9 + np.sqrt(cm["n_routes"]) * 2.1, 9, 24), color=cm["n_routes"], colorscale=P.SEQ,
                opacity=0.95, showscale=True,
                colorbar=dict(title=dict(text=f"Routes ≤ {dist_thr} m", side="right"), thickness=10, len=0.6,
                              tickfont=dict(color=P.INK2), outlinewidth=0)),
    text=cm["label"].str.slice(0, 60),
    customdata=cm[["camera_id", "n_routes", "n_bmta", "n_tsb", "progress", "colors", "routes"]].to_numpy(),
    hovertemplate=("<b>%{text}</b> (camera %{customdata[0]})<br>"
                   "%{customdata[1]} routes · BMTA %{customdata[2]}, TSB %{customdata[3]}<br>"
                   "Average position on route: %{customdata[4]:.0f}%<br>"
                   "Expected colours: %{customdata[5]}<br>Routes (position):<br>  %{customdata[6]}<extra></extra>")))
if sel_cam is not None:
    center, zoom = dict(lat=cam_idx.at[sel_cam, "latitude"], lon=cam_idx.at[sel_cam, "longitude"]), 12.3
    if not has_shapes:
        st.caption("Route lines for the focused camera need shapes.csv; its routes are listed below instead.")
else:
    center, zoom = dict(lat=S.CAMS["latitude"].mean(), lon=S.CAMS["longitude"].mean()), 11.0
sh.style_map(fig, 560, center, zoom, legend=show_lines or sel_cam is not None)
sh.show(fig)

sub = filt[filt["camera_id"] == sel_cam] if sel_cam is not None else filt
a, b = st.columns([2, 3], gap="large")
with a:
    st.subheader("Where along the route are the cameras?")
    fig = px.histogram(sub, x="route_progress", nbins=20, color="agency_id",
                       color_discrete_map={"BMTA": P.BLUE, "TSB": P.ORANGE},
                       labels={"route_progress": "Position on route (0 = start, 1 = end)", "agency_id": ""})
    fig.update_traces(marker_line_color=P.SURFACE, marker_line_width=1)
    fig.update_yaxes(title="Camera-route pairs")
    fig.update_layout(bargap=0.05)
    sh.style(fig, 340)
    sh.show(fig)
with b:
    st.subheader(f"Matched routes ({len(sub):,})" + (f" for camera {sel_cam}" if sel_cam is not None else ""))
    st.dataframe(sub[["camera_id", "agency_id", "route_short_name", "direction_id", "dist_m", "route_progress",
                      "bmta_route_id", "possible_bus_colors", "color_source"]].head(300),
                 hide_index=True, width="stretch", height=340,
                 column_config={"camera_id": "Camera", "agency_id": "Operator", "route_short_name": "Route",
                                "direction_id": "Dir.",
                                "dist_m": st.column_config.NumberColumn("Distance (m)", format="%.0f"),
                                "route_progress": st.column_config.NumberColumn("Position", format="%.2f"),
                                "bmta_route_id": "BMTA id", "possible_bus_colors": "Route colours",
                                "color_source": "Colour source"})
