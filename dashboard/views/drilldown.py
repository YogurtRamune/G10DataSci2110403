"""One district in depth: KPIs vs. city, livery mix, hourly profile, routes, route colours, weather."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import shared as sh

P, S = sh.palette(), sh.scope()
D = S.D

st.title("District drill-down")
if D.empty:
    st.info("No districts selected.")
    st.stop()

opts = D.sort_values("district_en")["label"].tolist()
default = D.loc[D["detections"].idxmax(), "label"]
choice = st.selectbox("District", opts, index=opts.index(default) if default in opts else 0)
row = D[D["label"] == choice].iloc[0]
name = row["thai_name"]

cards = [
    ("Population", "population", ",.0f", ""),
    ("Tax per resident", "tax_per_capita", ",.0f", "฿"),
    ("Stops per 10k", "stops_per_10k", ".1f", ""),
    ("Bus routes", "n_routes", ",.0f", ""),
    ("Vehicles per camera", "detections_per_camera", ",.0f", ""),
    ("Median Sansiri price", "median_price_m", ",.1f", " M฿"),
]
for c, (label, col, spec, unit) in zip(st.columns(len(cards)), cards):
    v, med = row[col], S.CITY_MEDIAN[col]
    val = "—" if pd.isna(v) else (f"{unit}{v:{spec}}" if unit == "฿" else f"{v:{spec}}{unit}")
    delta = None if pd.isna(v) or pd.isna(med) or med == 0 else f"{v / med - 1:+.0%} vs city median"
    c.metric(label, val, delta, delta_color="off", border=True)

ddet = S.DET[(S.DET["thai_name"] == name) & S.DET["livery_group"].isin(S.liveries)]
dcams = S.CAMS[S.CAMS["thai_name"] == name]
a, b = st.columns(2, gap="large")
with a:
    st.subheader("Livery mix")
    if ddet.empty:
        st.caption("No CCTV cameras in this district.")
    else:
        lv = ddet["livery_group"].value_counts().reindex(sh.LIVERY_ORDER).dropna().sort_values(ascending=False)
        fig = go.Figure(go.Bar(
            x=lv.values, y=lv.index, orientation="h", marker_color=[P.LIVERY_COLORS[i] for i in lv.index],
            customdata=(100 * lv.values / lv.sum()),
            hovertemplate="<b>%{y}</b><br>%{x:,} vehicles (%{customdata:.1f}%)<extra></extra>"))
        fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=P.INK))
        fig.update_xaxes(title="Vehicles detected")
        fig.update_layout(bargap=0.3)
        sh.style(fig, 320, legend=False)
        sh.show(fig)
with b:
    st.subheader("Time of day vs. city")
    if ddet.empty:
        st.caption("No CCTV cameras in this district.")
    else:
        def profile(x: pd.DataFrame) -> pd.Series:
            h = x[x["hour"].between(6, 20)].groupby("hour").size().reindex(range(6, 21), fill_value=0)
            return 100 * h / h.sum()
        city, here = profile(S.DET[S.DET["livery_group"].isin(S.liveries)]), profile(ddet)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=city.index, y=city.values, name="All CCTV districts", mode="lines",
                                 line=dict(color=P.OTHER_GRAY, width=2), hovertemplate="%{y:.1f}%"))
        fig.add_trace(go.Scatter(x=here.index, y=here.values, name=row["district_en"], mode="lines+markers",
                                 line=dict(color=P.BLUE, width=2),
                                 marker=dict(size=8, line=dict(color=P.SURFACE, width=2)),
                                 hovertemplate="%{y:.1f}%"))
        fig.update_xaxes(tickvals=list(range(6, 21, 2)), ticktext=[f"{h:02d}:00" for h in range(6, 21, 2)])
        fig.update_yaxes(title="Share of day's vehicles (%)", rangemode="tozero")
        fig.update_layout(hovermode="x unified")
        sh.style(fig, 320)
        sh.show(fig)

st.subheader("Bus routes these cameras could be seeing")
cam_routes, _ = sh.camera_routes(S.radius_m)
dcr = cam_routes[cam_routes["camera_id"].isin(dcams["camera_id"])]
if dcams.empty:
    st.caption("No CCTV cameras in this district.")
elif dcr.empty:
    st.caption(f"No bus stop within {S.radius_m} m of this district's cameras.")
else:
    drt = sh.route_table(dcr)
    st.caption(f"{len(drt)} routes stop within {S.radius_m} m of at least one of the {len(dcams)} cameras. "
               "Scheduled buses/day is for the busiest camera on that route.")
    st.dataframe(drt, hide_index=True, width="stretch", column_config=sh.route_cols(), height=320)

if len(dcams):
    st.subheader("Do the buses seen match the routes passing?")
    bd = sh.bt_core()["bus_det"]
    bd = bd[bd["cctv_id"].isin(dcams["camera_id"]) & bd["color"].isin(S.bus_codes)]
    if bd.empty:
        st.caption("No city-bus detections at this district's cameras for the selected liveries.")
    else:
        agree = bd.groupby("color")["matches_route_color"].agg(["mean", "size"]).reset_index()
        agree["label"] = agree["color"].map(sh.CODE_TO_LABEL)
        agree = agree.sort_values("size", ascending=False)
        st.caption(f"{100 * bd['matches_route_color'].mean():.0f}% of the {len(bd):,} city buses seen here "
                   "have a livery used by a scheduled route passing within 50 m of the camera.")
        fig = go.Figure(go.Bar(
            x=100 * agree["mean"], y=agree["label"], orientation="h",
            marker_color=[P.CODE_COLORS[c] for c in agree["color"]], customdata=agree[["size"]],
            hovertemplate="<b>%{y}</b><br>%{x:.0f}% match a passing route · %{customdata[0]:,} seen"
                          "<extra></extra>"))
        fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=P.INK))
        fig.update_xaxes(title="Matches a passing route's colour (%)", range=[0, 105])
        fig.update_layout(bargap=0.3)
        sh.style(fig, 40 * len(agree) + 80, legend=False)
        sh.show(fig)

st.subheader("Weather at this district's cameras (25–31 Aug 2026)")
w = S.WEATHER[S.WEATHER["thai_name"] == name]
if w.empty:
    st.caption("No CCTV cameras, so no camera-level weather for this district.")
else:
    wc = st.columns(4)
    wc[0].metric("Avg temperature", f"{w['temperature_c'].mean():.1f} °C", border=True)
    wc[1].metric("Max temperature", f"{w['temperature_c'].max():.1f} °C", border=True)
    wc[2].metric("Rain over the week", f"{w.groupby('camera_id')['rain_mm'].sum().mean():.1f} mm",
                 border=True, help="Weekly total, averaged over the district's cameras.")
    wc[3].metric("Max wind gust", f"{w['wind_gust_kmh'].max():.0f} km/h", border=True)

c1, c2 = st.columns(2, gap="large")
with c1:
    st.markdown(f"**CCTV cameras ({len(dcams)})**")
    if len(dcams):
        st.dataframe(dcams[["camera_id", "label", "detections", "image_count"]]
                     .sort_values("detections", ascending=False), hide_index=True, width="stretch",
                     column_config={"camera_id": "ID", "label": "Location", "detections": "Vehicles",
                                    "image_count": "Snapshots"})
with c2:
    dh = S.HOUSING[(S.HOUSING["thai_name"] == name) & S.HOUSING["type"].isin(S.ptypes)]
    st.markdown(f"**Sansiri projects ({len(dh)})**")
    if len(dh):
        st.dataframe(dh[["title", "type", "price_m", "url"]].sort_values("price_m"),
                     hide_index=True, width="stretch",
                     column_config={"title": "Project", "type": "Type",
                                    "price_m": st.column_config.NumberColumn("From (M฿)", format="%.2f"),
                                    "url": st.column_config.LinkColumn("Link", display_text="sansiri.com")})
