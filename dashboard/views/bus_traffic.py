"""CCTV vehicle traffic: livery mix by district, time of day, day of week, busiest cameras."""
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import shared as sh

P, S = sh.palette(), sh.scope()
det, cams = S.det, S.cams

st.title("Bus traffic on CCTV")
st.caption("Vehicles the YOLO + colour classifier found in BMA CCTV snapshots, 25–31 Aug 2026, "
           "06:00–21:00. 'Other vehicles' groups trucks, vans, coaches and unclassified.")

if det.empty:
    st.info("No CCTV detections for the current filters. CCTV cameras cover 20 districts.")
    st.stop()

st.subheader("Vehicle livery mix by district")
share = st.toggle("Show as share of district total", value=False)
mix = det.groupby(["thai_name", "livery_group"]).size().rename("n").reset_index()
mix["district"] = mix["thai_name"].map(S.name_to_en)
order = mix.groupby("district")["n"].sum().sort_values(ascending=False).index.tolist()
fig = px.bar(mix, y="district", x="n", color="livery_group", orientation="h",
             category_orders={"livery_group": sh.LIVERY_ORDER, "district": order},
             color_discrete_map=P.LIVERY_COLORS,
             labels={"n": "Vehicles detected", "district": "", "livery_group": ""})
fig.update_traces(marker_line_color=P.SURFACE, marker_line_width=1,
                  hovertemplate="<b>%{y}</b><br>%{fullData.name}: %{x:,}<extra></extra>")
if share:
    fig.update_layout(barnorm="percent")
    fig.update_xaxes(title="Share of vehicles detected (%)")
    fig.update_traces(hovertemplate="<b>%{y}</b><br>%{fullData.name}: %{x:.1f}%<extra></extra>")
fig.update_yaxes(showgrid=False, tickfont=dict(color=P.INK))
fig.update_layout(bargap=0.3, legend_traceorder="normal")
sh.style(fig, max(320, 26 * len(order) + 90))
sh.show(fig)

a, b = st.columns(2, gap="large")
with a:
    st.subheader("Time of day")
    hrs = det[det["hour"].between(6, 20)]
    hourly = (hrs.groupby("hour").size() / hrs["timestamp"].dt.date.nunique()).reindex(range(6, 21), fill_value=0)
    fig = go.Figure(go.Scatter(
        x=hourly.index, y=hourly.values, mode="lines+markers", line=dict(color=P.BLUE, width=2),
        marker=dict(size=8, color=P.BLUE, line=dict(color=P.SURFACE, width=2)),
        hovertemplate="%{x}:00 · %{y:,.0f} vehicles/day<extra></extra>"))
    fig.update_xaxes(title="Hour of day", tickmode="array", tickvals=list(range(6, 21, 2)),
                     ticktext=[f"{h:02d}:00" for h in range(6, 21, 2)])
    fig.update_yaxes(title="Vehicles detected per day", rangemode="tozero")
    fig.update_layout(hovermode="x")
    sh.style(fig, 340, legend=False)
    sh.show(fig)
    st.caption("Average per day across the week. Hour 21 is omitted because capture stops at 21:00.")
with b:
    st.subheader("Day of week")
    dow = det.groupby(det["timestamp"].dt.dayofweek).size().reindex(range(7), fill_value=0)
    fig = go.Figure(go.Bar(x=sh.DAYS, y=dow.values, marker_color=P.BLUE,
                           hovertemplate="%{x}: %{y:,} vehicles<extra></extra>"))
    fig.update_yaxes(title="Vehicles detected")
    fig.update_xaxes(showgrid=False)
    fig.update_layout(bargap=0.35)
    sh.style(fig, 340, legend=False)
    sh.show(fig)
    st.caption("One snapshot week (Tue 25 – Mon 31 Aug 2026), so each weekday is a single day.")

st.subheader("Busiest cameras")
top = cams.assign(n=cams["camera_id"].map(det["camera_id"].value_counts()).fillna(0)).nlargest(15, "n")
top = top[top["n"] > 0]
top["name"] = top["label"].str.slice(0, 60) + " · " + top["thai_name"].map(S.name_to_en)
fig = go.Figure(go.Bar(
    x=top["n"], y=top["name"], orientation="h", marker_color=P.BLUE, customdata=top[["camera_id", "image_count"]],
    hovertemplate="<b>%{y}</b><br>Camera %{customdata[0]}: %{x:,} vehicles in %{customdata[1]:,} snapshots"
                  "<extra></extra>"))
fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=P.INK))
fig.update_xaxes(title="Vehicles detected")
fig.update_layout(bargap=0.3)
sh.style(fig, 22 * len(top) + 80, legend=False)
sh.show(fig)
