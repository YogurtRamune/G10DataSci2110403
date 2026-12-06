"""City overview: district KPIs, metric map & ranking, tax vs. bus-stop density."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import shared as sh

P, S = sh.palette(), sh.scope()
D, ALL_D = S.D, S.ALL_D

st.title("Bangkok Bus & District Insights")
st.caption("Population, tax, the bus network, CCTV bus traffic and tracking, weather and Sansiri "
           "housing, rolled up to Bangkok's 50 districts (เขต).")

k = st.columns(6)
k[0].metric("Residents", f"{D['population'].sum():,.0f}", border=True)
k[1].metric("Tax revenue", f"฿{D['tax_total'].sum() / 1e9:,.2f}B", border=True,
            help="Sum of all local tax types, BMA collection data.")
k[2].metric("Bus routes", f"{S.ROUTE_D[S.ROUTE_D['thai_name'].isin(S.sel_names)]['route_id'].nunique():,}",
            border=True, help="Distinct routes with at least one stop in the selection.")
k[3].metric("Bus stops", f"{D['n_stops'].sum():,}", border=True)
k[4].metric("Vehicles seen on CCTV", f"{len(S.det):,}", border=True,
            help=f"{len(S.cams)} cameras, 25–31 Aug 2026, 06:00–21:00, selected liveries.")
med_price = S.hous["price_m"].median()
k[5].metric("Median Sansiri price", "—" if pd.isna(med_price) else f"{med_price:,.1f} M฿", border=True,
            help=f"Starting price across {len(S.hous)} projects.")

metric_name = st.selectbox("Map & ranking metric", list(sh.METRICS), index=3)
metric_col, metric_fmt = sh.METRICS[metric_name]

left, right = st.columns([3, 2], gap="large")
with left:
    st.subheader(f"{metric_name} by district")
    t1, t2 = st.columns(2)
    show_cams = t1.toggle("Show CCTV cameras", value=False)
    show_proj = t2.toggle("Show Sansiri projects", value=False)

    fig = go.Figure()
    has, nodata = D[D[metric_col].notna()], D[D[metric_col].isna()]
    size = lambda pop: 10 + 34 * np.sqrt(pop / ALL_D["population"].max())
    if len(nodata):
        fig.add_trace(go.Scattermap(
            lat=nodata["latitude"], lon=nodata["longitude"], mode="markers",
            marker=dict(size=size(nodata["population"]), color=P.OTHER_GRAY, opacity=0.35),
            name="No data", text=nodata["label"],
            hovertemplate="<b>%{text}</b><br>No data for this metric<extra></extra>"))
    fig.add_trace(go.Scattermap(
        lat=has["latitude"], lon=has["longitude"], mode="markers",
        marker=dict(size=size(has["population"]), color=has[metric_col], colorscale=P.SEQ, opacity=0.85,
                    showscale=True, colorbar=dict(title=dict(text="", side="right"), thickness=10, len=0.6,
                                                  tickfont=dict(color=P.INK2), outlinewidth=0)),
        name=metric_name, text=has["label"], customdata=np.column_stack([has["population"], has[metric_col]]),
        hovertemplate=("<b>%{text}</b><br>" + metric_name + ": %{customdata[1]:" + metric_fmt
                       + "}<br>Population: %{customdata[0]:,.0f}<extra></extra>")))
    if show_cams and len(S.cams):
        fig.add_trace(go.Scattermap(
            lat=S.cams["latitude"], lon=S.cams["longitude"], mode="markers",
            marker=dict(size=7, color=P.INK), name="CCTV camera", text=S.cams["label"],
            customdata=S.cams[["detections"]],
            hovertemplate="<b>%{text}</b><br>Vehicles seen: %{customdata[0]:,}<extra>CCTV</extra>"))
    if show_proj and len(S.hous):
        fig.add_trace(go.Scattermap(
            lat=S.hous["latitude"], lon=S.hous["longitude"], mode="markers",
            marker=dict(size=9, color=P.ORANGE), name="Sansiri project", text=S.hous["title"],
            customdata=S.hous[["type", "price_m"]],
            hovertemplate="<b>%{text}</b><br>%{customdata[0]} · from %{customdata[1]:.2f} M฿"
                          "<extra>Sansiri</extra>"))
    sh.style_map(fig, 600, dict(lat=13.76, lon=100.58), 9.4, legend=show_cams or show_proj)
    sh.show(fig)
    st.caption("Bubble size = population; position = district centroid.")

with right:
    st.subheader("Ranking")
    mode = st.radio("Show", ["Top 15", "Bottom 15", "All"], horizontal=True, label_visibility="collapsed")
    r = D.dropna(subset=[metric_col]).sort_values(metric_col, ascending=False)
    r = r.head(15) if mode == "Top 15" else r.tail(15) if mode == "Bottom 15" else r
    fig = go.Figure(go.Bar(
        x=r[metric_col], y=r["district_en"], orientation="h", marker_color=P.BLUE, customdata=r[["thai_name"]],
        hovertemplate="<b>%{y}</b> (%{customdata[0]})<br>%{x:" + metric_fmt + "}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=P.INK))
    fig.update_layout(bargap=0.3)
    sh.style(fig, max(320, 22 * len(r) + 60), legend=False)
    sh.show(fig)
    n_missing = D[metric_col].isna().sum()
    if n_missing:
        st.caption(f"{n_missing} of {len(D)} districts have no data for this metric.")

st.subheader("Who pays the most tax, and who gets the most bus stops?")
s = D.dropna(subset=["tax_per_capita", "stops_per_10k"])
if len(s):
    lab = pd.concat([s.nlargest(3, "tax_per_capita"), s.nlargest(3, "stops_per_10k"),
                     s.nsmallest(2, "stops_per_10k")]).drop_duplicates("thai_name")
    fig = go.Figure(go.Scatter(
        x=s["tax_per_capita"], y=s["stops_per_10k"], mode="markers",
        marker=dict(size=10 + 30 * np.sqrt(s["population"] / ALL_D["population"].max()),
                    color=P.BLUE, opacity=0.75, line=dict(color=P.SURFACE, width=2)),
        text=s["label"], customdata=s[["population"]],
        hovertemplate=("<b>%{text}</b><br>Tax per resident: ฿%{x:,.0f}"
                       "<br>Stops per 10k: %{y:.1f}<br>Population: %{customdata[0]:,.0f}<extra></extra>")))
    fig.add_trace(go.Scatter(
        x=lab["tax_per_capita"], y=lab["stops_per_10k"], mode="text", text=lab["district_en"],
        textposition="top center", textfont=dict(color=P.INK2, size=11), hoverinfo="skip"))
    fig.add_hline(y=S.CITY_MEDIAN["stops_per_10k"], line=dict(color=P.AXIS, width=1))
    fig.add_vline(x=S.CITY_MEDIAN["tax_per_capita"], line=dict(color=P.AXIS, width=1))
    fig.update_xaxes(type="log", title="Tax revenue per resident (฿, log scale)")
    fig.update_yaxes(title="Bus stops per 10k residents")
    sh.style(fig, 440, legend=False)
    sh.show(fig)
    st.caption("Lines mark the city medians. Bubble size = population. Stops are assigned "
               "to the nearest district centroid, so counts are approximate.")
