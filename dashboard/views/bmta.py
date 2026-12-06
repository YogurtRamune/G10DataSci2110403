"""BMTA bus-line colour catalogue scraped from bmta.co.th/bus-lines, with CCTV coverage per route."""
import plotly.graph_objects as go
import streamlit as st

import shared as sh

P, S = sh.palette(), sh.scope()
C = sh.bt_core()
colors, cards = C["bmta_colors"], C["bmta_cards"]
COLOR_HEX = {"red": P.RED, "orange": P.ORANGE, "lightblue": P.AQUA, "blue": P.BLUE}

st.title("BMTA colour catalogue")
st.caption("Bus-line colours scraped from bmta.co.th/bus-lines. This is what *Bus colours vs routes* and the "
           "tracker use to decide which liveries a route can run.")

multi = int(colors["bus_color"].str.contains(",").sum())
k = st.columns(3)
k[0].metric("BMTA routes", f"{len(colors):,}", border=True)
k[1].metric("Scraped bus cards", f"{len(cards):,}", border=True)
k[2].metric("Routes running several colours", f"{multi:,}", f"{100 * multi / len(colors):.0f}% of routes",
            delta_color="off", border=True)

a, b = st.columns(2, gap="large")
with a:
    st.subheader("Routes by colour combination")
    combo = colors["bus_color"].value_counts()
    fig = go.Figure(go.Bar(x=combo.values, y=combo.index, orientation="h", marker_color=P.BLUE,
                           hovertemplate="<b>%{y}</b><br>%{x} routes<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=P.INK))
    fig.update_xaxes(title="Routes")
    fig.update_layout(bargap=0.3)
    sh.style(fig, max(300, 28 * len(combo) + 60), legend=False)
    sh.show(fig)
with b:
    st.subheader("Bus cards by colour")
    cc = cards["bus_color"].value_counts()
    fig = go.Figure(go.Bar(x=cc.index, y=cc.values, marker_color=[COLOR_HEX.get(c, P.OTHER_GRAY) for c in cc.index],
                           hovertemplate="<b>%{x}</b><br>%{y} cards<extra></extra>"))
    fig.update_xaxes(showgrid=False, tickfont=dict(color=P.INK))
    fig.update_yaxes(title="Cards")
    fig.update_layout(bargap=0.35)
    sh.style(fig, max(300, 28 * len(combo) + 60), legend=False)
    sh.show(fig)

cams_per_route = (C["cctv_route_colors"].dropna(subset=["bmta_route_id"]).groupby("bmta_route_id")["camera_id"]
                  .nunique().rename("cameras"))
names = cards.groupby("route_id", as_index=False).agg(route_name=("route_name", "first"),
                                                      service_hours=("service_hours", "first"))
table = colors.merge(names, on="route_id", how="left").merge(cams_per_route, left_on="route_id", right_index=True,
                                                             how="left")
table["cameras"] = table["cameras"].fillna(0).astype(int)

q = st.text_input("Search routes", placeholder="Route number, name or colour, e.g. 26, orange, มีนบุรี")
if q.strip():
    ql = q.strip().lower()
    table = table[table["route_id"].str.lower().str.contains(ql, na=False, regex=False)
                  | table["bus_color"].str.lower().str.contains(ql, na=False, regex=False)
                  | table["route_name"].str.lower().str.contains(ql, na=False, regex=False)]
st.dataframe(table.sort_values("cameras", ascending=False), hide_index=True, width="stretch",
             column_config={"route_id": "Route", "bus_color": "Colours", "route_name": "Route name",
                            "service_hours": "Service hours",
                            "cameras": st.column_config.NumberColumn("CCTV cameras on route",
                                                                     help="Cameras within 50 m of this route.")})
