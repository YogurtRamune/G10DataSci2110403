"""Camera corridor graph: cameras linked when they are consecutive along a shared bus route."""
import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import shared as sh

P, S = sh.palette(), sh.scope()
C = sh.bt_core()
ge_all, route_edges = C["graph_edges"], C["route_edges"]
G = sh.camera_graph()
cam_idx = S.CAMS.set_index("camera_id")

st.title("Camera corridor graph")
st.caption("Cameras are linked only when they are consecutive along a bus route (A → B → C gives A–B and B–C, "
           "never A–C); edge weight = distance along the route. This graph is what the tracker walks to "
           "follow a bus from camera to camera. Uses every camera.")

components = sorted(nx.connected_components(G), key=len, reverse=True)
k = st.columns(4)
k[0].metric("Camera links", f"{G.number_of_edges():,}", border=True)
k[1].metric("Largest connected corridor", f"{len(components[0])} / {G.number_of_nodes()} cameras", border=True)
k[2].metric("Isolated cameras", f"{sum(len(c) == 1 for c in components)}", border=True,
            help="Cameras with no shared route to any other camera, so buses there can't be tracked onwards.")
k[3].metric("Median link length", f"{ge_all['route_dist_m'].median() / 1000:.1f} km", border=True)

g1, g2, g3 = st.columns([1, 1, 1.5])
min_shared = g1.slider("Min shared routes per link", 1, int(ge_all["n_routes"].max()), 1)
max_km = g2.slider("Max link distance along route (km)", 1, 26, 26)
chain_opts = ["None (show the whole graph)"] + sorted(route_edges["route_label"].dropna().unique())
chain = g3.selectbox("Trace one route's camera chain", chain_opts)
ge = ge_all[(ge_all["n_routes"] >= min_shared) & (ge_all["route_dist_m"] <= max_km * 1000)]

nodes = S.CAMS[["camera_id", "label", "latitude", "longitude"]].copy()
nodes["degree"] = nodes["camera_id"].map(dict(G.degree())).fillna(0).astype(int)
nodes["neighbors"] = nodes["camera_id"].map(
    lambda c: ", ".join(str(n) for n in sorted(G.neighbors(int(c)))) if int(c) in G else "")

fig = go.Figure()
for lo, hi, width, color, name in [(1, 1, 1.5, P.OTHER_GRAY, "1 route"), (2, 4, 2.5, P.SEQ[2], "2–4 routes"),
                                   (5, 999, 4.0, P.SEQ[-1], "5+ routes")]:
    sub = ge[ge["n_routes"].between(lo, hi)]
    lat, lon = [], []
    for r in sub.itertuples():
        lat += [cam_idx.at[r.u, "latitude"], cam_idx.at[r.v, "latitude"], None]
        lon += [cam_idx.at[r.u, "longitude"], cam_idx.at[r.v, "longitude"], None]
    fig.add_trace(go.Scattermap(lat=lat, lon=lon, mode="lines", line=dict(width=width, color=color),
                                name=f"Links sharing {name} ({len(sub)})", hoverinfo="skip"))
if not ge.empty:  # invisible midpoints carry the link hover
    mid = ge.assign(
        lat=(cam_idx.loc[ge["u"], "latitude"].to_numpy() + cam_idx.loc[ge["v"], "latitude"].to_numpy()) / 2,
        lon=(cam_idx.loc[ge["u"], "longitude"].to_numpy() + cam_idx.loc[ge["v"], "longitude"].to_numpy()) / 2,
        routes_short=ge["routes"].astype(str).map(lambda s: s[:140] + ("…" if len(s) > 140 else "")))
    fig.add_trace(go.Scattermap(
        lat=mid["lat"], lon=mid["lon"], mode="markers", marker=dict(size=10, opacity=0), showlegend=False,
        customdata=mid[["u", "v", "route_dist_m", "straight_dist_m", "n_routes", "directions",
                        "routes_short"]].to_numpy(),
        hovertemplate=("<b>Camera %{customdata[0]} – %{customdata[1]}</b><br>"
                       "Along the route: %{customdata[2]:,.0f} m · straight line: %{customdata[3]:,.0f} m<br>"
                       "Directions: %{customdata[5]}<br>%{customdata[4]} routes: %{customdata[6]}<extra></extra>")))

chain_tbl = pd.DataFrame()
if chain != chain_opts[0]:
    sub = route_edges[route_edges["route_label"] == chain]
    if not sub.empty:
        sid = sub["shape_id"].value_counts().idxmax()  # the shape with the most camera-to-camera steps
        chain_tbl = sub[sub["shape_id"] == sid].sort_values("from_progress")
        cams = [int(chain_tbl["from_cam"].iloc[0])] + chain_tbl["to_cam"].astype(int).tolist()
        fig.add_trace(go.Scattermap(
            lat=[cam_idx.at[c, "latitude"] for c in cams], lon=[cam_idx.at[c, "longitude"] for c in cams],
            mode="lines+markers", name=f"{chain}: {len(cams)} cameras",
            line=dict(width=4.5, color=P.ORANGE), marker=dict(size=11, color=P.ORANGE),
            text=[f"Step {i + 1}: camera {c} · {S.cam_name[c]}" for i, c in enumerate(cams)],
            hovertemplate="<b>%{text}</b><extra></extra>"))

fig.add_trace(go.Scattermap(
    lat=nodes["latitude"], lon=nodes["longitude"], mode="markers", name="CCTV cameras",
    marker=dict(size=np.clip(8 + nodes["degree"] * 1.4, 8, 22), color=nodes["degree"], colorscale=P.SEQ,
                showscale=True, colorbar=dict(title=dict(text="Linked cameras", side="right"), thickness=10,
                                              len=0.6, tickfont=dict(color=P.INK2), outlinewidth=0)),
    text=nodes["label"].str.slice(0, 60), customdata=nodes[["camera_id", "degree", "neighbors"]].to_numpy(),
    hovertemplate=("<b>%{text}</b> (camera %{customdata[0]})<br>Linked to %{customdata[1]} cameras: "
                   "%{customdata[2]}<extra></extra>")))
sh.style_map(fig, 580, dict(lat=nodes["latitude"].mean(), lon=nodes["longitude"].mean()), 11.0, legend=True)
sh.show(fig)
st.caption(f"{len(ge)} of {len(ge_all)} links shown. Camera colour and size = how many cameras it links to.")

if not chain_tbl.empty:
    st.markdown(f"**Camera sequence along {chain}** (shape {chain_tbl['shape_id'].iloc[0]})")
    st.dataframe(chain_tbl.assign(from_location=chain_tbl["from_cam"].map(S.cam_name),
                                  to_location=chain_tbl["to_cam"].map(S.cam_name))[
                     ["from_cam", "from_location", "to_cam", "to_location", "from_progress", "to_progress",
                      "route_dist_m"]], hide_index=True, width="stretch")

a, b = st.columns([3, 2], gap="large")
with a:
    st.subheader("Busiest shared corridors")
    top = ge.sort_values("n_routes", ascending=False).head(15)
    st.dataframe(top.assign(from_loc=top["u"].map(S.cam_name), to_loc=top["v"].map(S.cam_name))[
                     ["u", "from_loc", "v", "to_loc", "n_routes", "route_dist_m", "straight_dist_m", "directions"]],
                 hide_index=True, width="stretch",
                 column_config={"u": "From", "from_loc": "", "v": "To", "to_loc": "", "n_routes": "Shared routes",
                                "route_dist_m": st.column_config.NumberColumn("Along route (m)", format="%.0f"),
                                "straight_dist_m": st.column_config.NumberColumn("Straight (m)", format="%.0f"),
                                "directions": "Directions"})
with b:
    st.subheader("Link length")
    fig = px.histogram(ge, x="route_dist_m", nbins=25, labels={"route_dist_m": "Distance along route (m)"})
    fig.update_traces(marker_color=P.BLUE, marker_line_color=P.SURFACE, marker_line_width=1)
    fig.update_yaxes(title="Links")
    fig.update_layout(bargap=0.05)
    sh.style(fig, 380, legend=False)
    sh.show(fig)
    if not ge.empty:
        st.caption(f"Median {ge['route_dist_m'].median():,.0f} m between consecutive cameras.")
