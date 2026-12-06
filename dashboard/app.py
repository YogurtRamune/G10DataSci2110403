"""Bangkok Bus & District Insights: the combined dashboard.

Brings together dashboard.py (district BI: population, tax, bus network, CCTV traffic,
weather, Sansiri housing) and bus_track_dashboard.py (bus liveries vs. routes, cross-camera
bus tracking, camera corridor graph, BMTA colour catalogue) behind one sidebar.

Run from this folder:
    streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

import shared as sh

st.set_page_config(page_title="Bangkok Bus & District Insights", page_icon="🚌", layout="wide")

page = lambda path, title, icon, **kw: st.Page(path, title=title, icon=f":material/{icon}:", **kw)
nav = st.navigation({
    "City": [
        page("views/overview.py", "Overview", "map", default=True),
        page("views/housing.py", "Housing", "home"),
        page("views/drilldown.py", "District drill-down", "location_city"),
    ],
    "Buses & CCTV": [
        page("views/bus_traffic.py", "Bus traffic", "directions_bus"),
        page("views/colours_routes.py", "Bus colours vs routes", "palette"),
        page("views/timetable.py", "Timetable vs CCTV", "schedule"),
        page("views/weather.py", "Weather vs CCTV", "rainy"),
        page("views/tracking.py", "Bus tracking", "conversion_path"),
    ],
    "Route network": [
        page("views/route_mapping.py", "Camera ↔ route mapping", "route"),
        page("views/corridor_graph.py", "Camera corridor graph", "hub"),
        page("views/bmta.py", "BMTA colour catalogue", "list_alt"),
    ],
    "Data": [page("views/data.py", "District table", "table")],
})
sh.sidebar_filters()
nav.run()

st.divider()
st.caption(
    "**Sources:** population — Wikipedia list of Bangkok districts · tax — BMA collection by district · "
    "bus routes & stops — transitbangkok.com / GTFS · CCTV snapshots (25–31 Aug 2026) — BMA cameras, vehicle "
    "livery from the project's YOLO + colour classifier · BMTA route colours — bmta.co.th · weather — "
    "Open-Meteo historical API · housing — sansiri.com.  \n"
    "**Method note:** there are no district boundary polygons in the data, so bus stops and housing projects "
    "are assigned to the nearest district centroid; district figures for stops and projects are approximate."
)
