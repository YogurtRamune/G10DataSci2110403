"""Sansiri housing: prices by type and district, and against bus-stop density."""
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import data_prep as dp
import shared as sh

P, S = sh.palette(), sh.scope()
hous = S.hous

st.title("Housing")
st.caption("Sansiri projects and their starting prices. Property types and projects outside Bangkok "
           "are set in the sidebar under *Housing & bus-route options*.")

if hous.empty:
    st.info("No Sansiri projects match the current filters.")
    st.stop()

a, b = st.columns(2, gap="large")
with a:
    st.subheader("Starting price by property type")
    fig = go.Figure()
    for t in [t for t in dp.HOUSING_FILES if t in set(hous["type"])]:
        h = hous[hous["type"] == t]
        fig.add_trace(go.Box(
            y=h["price_m"], name=t, boxpoints="all", jitter=0.4, pointpos=0,
            marker=dict(color=P.BLUE, size=7, opacity=0.6), line=dict(color=P.BLUE, width=2),
            fillcolor="rgba(0,0,0,0)", text=h["title"],
            hovertemplate="<b>%{text}</b><br>from %{y:.2f} M฿<extra></extra>"))
    fig.update_yaxes(type="log", title="Starting price (M฿, log scale)")
    fig.update_xaxes(showgrid=False, tickfont=dict(color=P.INK))
    sh.style(fig, 420, legend=False)
    sh.show(fig)
with b:
    st.subheader("Median price by district")
    m = (hous[hous["thai_name"] != dp.OUTSIDE_BKK].groupby("thai_name")["price_m"]
         .agg(["median", "size"]).reset_index().sort_values("median", ascending=False))
    m["district"] = m["thai_name"].map(S.name_to_en)
    fig = go.Figure(go.Bar(
        x=m["median"], y=m["district"], orientation="h", marker_color=P.BLUE, customdata=m[["size"]],
        hovertemplate="<b>%{y}</b><br>Median %{x:.2f} M฿ · %{customdata[0]} projects<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=P.INK))
    fig.update_xaxes(title="Median starting price (M฿)")
    fig.update_layout(bargap=0.3)
    sh.style(fig, max(420, 22 * len(m) + 60), legend=False)
    sh.show(fig)

st.subheader("Price vs. bus-stop density of the district")
hb = hous[hous["thai_name"] != dp.OUTSIDE_BKK].merge(
    S.ALL_D[["thai_name", "district_en", "stops_per_10k"]], on="thai_name")
if len(hb):
    fig = px.scatter(hb, x="stops_per_10k", y="price_m", facet_col="type",
                     category_orders={"type": list(dp.HOUSING_FILES)}, hover_name="title", log_y=True,
                     custom_data=["district_en"],
                     labels={"stops_per_10k": "District stops per 10k residents",
                             "price_m": "Starting price (M฿)", "type": ""})
    fig.update_traces(marker=dict(color=P.BLUE, size=9, opacity=0.75, line=dict(color=P.SURFACE, width=2)),
                      hovertemplate="<b>%{hovertext}</b><br>%{customdata[0]}"
                                    "<br>%{y:.2f} M฿ · %{x:.1f} stops/10k<extra></extra>")
    fig.for_each_annotation(lambda an: an.update(text=an.text.split("=")[-1], font=dict(color=P.INK)))
    sh.style(fig, 360, legend=False)
    sh.show(fig)
    st.caption("Bangkok projects only. Each dot is one project, placed at its district's stop density.")

st.dataframe(
    hous.sort_values("price_m", ascending=False)[["title", "type", "price_m", "project_area_rai", "thai_name", "url"]],
    hide_index=True, width="stretch",
    column_config={
        "title": "Project", "type": "Type",
        "price_m": st.column_config.NumberColumn("From (M฿)", format="%.2f"),
        "project_area_rai": st.column_config.NumberColumn("Area (rai)", format="%.1f"),
        "thai_name": "District",
        "url": st.column_config.LinkColumn("Link", display_text="sansiri.com"),
    })
