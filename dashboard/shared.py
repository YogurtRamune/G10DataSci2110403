"""Theme, cached data and sidebar filters shared by app.py and every page in views/."""
from __future__ import annotations

import importlib
from types import SimpleNamespace

import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import bus_track_prep as bt
import data_prep as dp

# A long-running Streamlit process (e.g. a deployed app after a git pull) can still hold the copy of
# data_prep it imported before the weather functions existed. Reloading updates that module in place,
# so every page's `import data_prep` sees the current code.
if not all(hasattr(dp, f) for f in ("summarize_weather", "build_camera_hours", "weather_effect")):
    dp = importlib.reload(dp)

FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
LIVERY_ORDER = list(dp.LIVERY_LABELS.values()) + [dp.OTHER_VEHICLES]
CODE_TO_LABEL = dp.LIVERY_LABELS  # detector code (red_cream, ...) -> display label
BASEMAPS = {"Auto (theme)": None, "Light": "carto-positron", "Dark": "carto-darkmatter",
            "OpenStreetMap": "open-street-map"}

METRICS = {
    "Population": ("population", ",.0f"),
    "Tax revenue per resident (฿)": ("tax_per_capita", ",.0f"),
    "Total tax revenue (M฿)": ("tax_total_m", ",.0f"),
    "Bus stops per 10k residents": ("stops_per_10k", ".1f"),
    "Bus routes serving district": ("n_routes", ",.0f"),
    "Buses seen per CCTV camera": ("detections_per_camera", ",.0f"),
    "Median Sansiri start price (M฿)": ("median_price_m", ",.1f"),
}

# Weather at each CCTV camera (Open-Meteo hourly, per camera coordinates).
# name -> (period summary column, format, hourly column, hourly band edges, band labels)
INF = float("inf")
WX_MEASURES = {
    "Rain": ("rain_mm", ".1f", "rain_mm", [0, 1e-9, 1, 3, INF],
             ["Dry", "Drizzle (<1 mm)", "1–3 mm", "3 mm +"]),
    "Temperature": ("temp_mean", ".1f", "temperature_c", [-INF, 26, 28, 30, INF],
                    ["< 26 °C", "26–28 °C", "28–30 °C", "30 °C +"]),
    "Wind speed": ("wind_mean", ".1f", "wind_speed_kmh", [0, 5, 10, 15, INF],
                   ["< 5 km/h", "5–10 km/h", "10–15 km/h", "15 km/h +"]),
    "Wind gust": ("gust_max", ".0f", "wind_gust_kmh", [0, 15, 25, 35, INF],
                  ["< 15 km/h", "15–25 km/h", "25–35 km/h", "35 km/h +"]),
}
WX_UNITS = {"Rain": "mm", "Temperature": "°C", "Wind speed": "km/h", "Wind gust": "km/h"}
WX_PERIOD_LABEL = {"Rain": "Total rain (mm)", "Temperature": "Average temperature (°C)",
                   "Wind speed": "Average wind speed (km/h)", "Wind gust": "Max wind gust (km/h)"}


# ------------------------------------------------------------------ theme
def _is_dark() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


def palette() -> SimpleNamespace:
    """Validated palette (dataviz reference instance), chosen per run for the viewer's theme."""
    dark = _is_dark()
    if dark:
        p = dict(INK="#efefef", INK2="#9c9c9c", GRID="#303030", AXIS="#474747", SURFACE="#191919",
                 SERIES=["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
                 OTHER_GRAY="#6b6b6b",
                 SEQ=["#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"],
                 # second sequential context (weather) takes the next slot's hue, orange
                 WX_SEQ=["#8f3a12", "#b8501a", "#e76624", "#f0874f", "#f6aa80", "#fbcdb2"],
                 THEME_MAP="carto-darkmatter")
    else:
        p = dict(INK="#191919", INK2="#666666", GRID="#e7e7e7", AXIS="#c2c2c2", SURFACE="#ffffff",
                 SERIES=["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
                 OTHER_GRAY="#8a8a8a",
                 SEQ=["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
                 WX_SEQ=["#f79f6c", "#f47230", "#cf561a", "#a04011", "#6f2a09"],
                 THEME_MAP="carto-positron")
    blue, orange, aqua, yellow, magenta, green, violet, red = p["SERIES"]
    livery = dict(zip(LIVERY_ORDER, [red, blue, orange, aqua, yellow, magenta, green, p["OTHER_GRAY"]]))
    return SimpleNamespace(
        **p, DARK=dark, BLUE=blue, ORANGE=orange, AQUA=aqua, YELLOW=yellow, MAGENTA=magenta,
        GREEN=green, VIOLET=violet, RED=red,
        LIVERY_COLORS=livery,  # display label -> colour
        CODE_COLORS={code: livery[label] for code, label in CODE_TO_LABEL.items()},  # detector code -> colour
        MAP_STYLE=BASEMAPS.get(st.session_state.get("basemap", "Auto (theme)")) or p["THEME_MAP"],
    )


def style(fig: go.Figure, height: int = 380, legend: bool = True) -> go.Figure:
    P = palette()
    fig.update_layout(
        height=height, margin=dict(l=4, r=12, t=36 if legend else 12, b=4),
        font=dict(family=FONT, color=P.INK2, size=12),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        showlegend=legend, barcornerradius=4,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, title=None, font=dict(color=P.INK2)),
        hoverlabel=dict(font=dict(family=FONT)),
    )
    # automargin: Streamlit's default Plotly template doesn't reserve room for tick labels, so with
    # these tight margins they would be clipped off the chart.
    fig.update_xaxes(gridcolor=P.GRID, linecolor=P.AXIS, zeroline=False, title_font_color=P.INK2, automargin=True)
    fig.update_yaxes(gridcolor=P.GRID, linecolor=P.AXIS, zeroline=False, title_font_color=P.INK2, automargin=True)
    return fig


def style_map(fig: go.Figure, height: int, center: dict, zoom: float, legend: bool = False) -> go.Figure:
    """Maps: basemap from the sidebar, legend tucked inside the top-left corner."""
    P = palette()
    style(fig, height, legend=legend)
    fig.update_layout(map=dict(style=P.MAP_STYLE, center=center, zoom=zoom),
                      margin=dict(l=0, r=0, t=0, b=0),
                      legend=dict(orientation="v", yanchor="top", y=0.99, xanchor="left", x=0.01,
                                  bgcolor="rgba(25,25,25,0.75)" if P.DARK else "rgba(255,255,255,0.85)"))
    return fig


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False})


def fmt(v, spec: str) -> str:
    return "—" if v is None or pd.isna(v) else format(v, spec)


# ------------------------------------------------------------------ district BI data
@st.cache_data(show_spinner="Joining district datasets…")
def bi() -> dict[str, pd.DataFrame]:
    t = dp.build_all()
    t["districts"]["tax_total_m"] = t["districts"]["tax_total"] / 1e6
    return t


@st.cache_data(show_spinner="Matching cameras to bus routes…")
def camera_routes(radius: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    t = bi()
    cr = dp.build_camera_routes(t["cameras"], t["route_stops"], t["routes"], t["trip_hourly"], radius)
    return cr, dp.summarize_camera_routes(t["cameras"], cr, t["detections"])


def route_table(cr: pd.DataFrame) -> pd.DataFrame:
    """Collapse camera x route x direction rows to one row per route."""
    if cr.empty:
        return pd.DataFrame()
    best = cr.sort_values("dist_m").drop_duplicates("route_id").set_index("route_id")
    per_cam = cr.groupby(["route_id", "camera_id"])["buses_per_day"].sum()  # both directions
    out = pd.DataFrame({
        "route": best["route_short_name"], "operator": best["operator"], "name": best["name_en"],
        "nearest_stop": best["stop_name_en"], "dist_m": best["dist_m"].round(0),
        "cameras": cr.groupby("route_id")["camera_id"].nunique(),
        "buses_per_day": per_cam.groupby("route_id").max().round(0),
    })
    return out.sort_values(["buses_per_day", "dist_m"], ascending=[False, True]).reset_index(drop=True)


def route_cols() -> dict:
    return {
        "route": "Route", "operator": "Operator", "name": "Route name", "nearest_stop": "Nearest stop",
        "dist_m": st.column_config.NumberColumn("Stop distance (m)", format="%d"),
        "cameras": "Cameras",
        "buses_per_day": st.column_config.NumberColumn(
            "Scheduled buses/day", format="%d", help="Both directions, 06:00–21:00, from GTFS headways."),
    }


@st.cache_data
def weather_summary(date: str | None) -> pd.DataFrame:
    return dp.summarize_weather(bi()["weather"], date)


@st.cache_data(show_spinner="Matching CCTV snapshots to hourly weather…")
def camera_hours(liveries: tuple[str, ...]) -> pd.DataFrame:
    t = bi()
    return dp.build_camera_hours(t["detections"][t["detections"]["livery_group"].isin(liveries)],
                                 t["weather"], t["cameras"])


@st.cache_data
def weather_effect(panel: pd.DataFrame, measure: str) -> pd.DataFrame:
    _, _, col, edges, labels = WX_MEASURES[measure]
    return dp.weather_effect(panel, col, edges, labels)


# ------------------------------------------------------------------ bus-tracking data
@st.cache_data(show_spinner="Loading bus-tracking datasets…")
def bt_core() -> dict[str, pd.DataFrame]:
    c = bt.load_core()
    c["cam_routes"] = bt.dedup_camera_routes(c["cctv_route_colors"])
    c["bus_det"] = bt.bus_detections(c["color_extra"], bt.expected_families(c["cam_routes"]))
    return c


@st.cache_resource
def camera_graph() -> nx.Graph:
    return bt.camera_graph(bi()["cameras"]["camera_id"], bt_core()["graph_edges"])


@st.cache_data(show_spinner="Running the bus-tracking algorithm…")
def tracker(**params) -> tuple[pd.DataFrame, pd.DataFrame]:
    c = bt_core()
    return bt.run_bus_tracker(c["color_extra"], c["route_edges"], c["cctv_route_colors"], **params)


@st.cache_data(show_spinner="Loading GTFS route lines…")
def route_shapes(shape_ids: tuple[str, ...]) -> pd.DataFrame:
    return bt.load_downsampled_route_shapes(shape_ids)


# ------------------------------------------------------------------ sidebar filters
def sidebar_filters() -> None:
    """Rendered by app.py on every page, so the selection carries across pages."""
    districts = bi()["districts"]
    with st.sidebar:
        st.header("Filters")
        st.multiselect("Districts", districts.sort_values("district_en")["label"].tolist(),
                       placeholder="All 50 districts", key="f_districts")
        st.multiselect("Vehicle liveries (CCTV)", LIVERY_ORDER, default=LIVERY_ORDER, key="f_liveries")
        with st.expander("Housing & bus-route options"):
            st.multiselect("Property types", list(dp.HOUSING_FILES), default=list(dp.HOUSING_FILES),
                           key="f_ptypes")
            st.toggle("Include Sansiri projects outside Bangkok", value=False, key="f_outside")
            st.slider("Camera ↔ bus-stop radius (m)", 100, 500, 200, step=50, key="f_radius",
                      help="A bus route counts as 'possibly seen' by a camera when one of its stops is "
                           "within this distance. 200 m gives the best agreement between the timetable "
                           "and what cameras detect. Used on Timetable vs CCTV and District drill-down.")
        st.selectbox("Basemap", list(BASEMAPS), key="basemap")
        st.caption("Leave *Districts* empty to include all 50. Network pages (tracking, route mapping, "
                   "camera graph) always use every camera, since buses cross district lines.")


def scope() -> SimpleNamespace:
    """The current selection: full tables plus the filtered slices every page works from."""
    t = bi()
    all_d, det_all, cams_all, housing = t["districts"], t["detections"], t["cameras"], t["housing"]
    picked = st.session_state.get("f_districts", [])
    liveries = st.session_state.get("f_liveries", LIVERY_ORDER)
    ptypes = st.session_state.get("f_ptypes", list(dp.HOUSING_FILES))
    sel = set(all_d.loc[all_d["label"].isin(picked), "thai_name"]) if picked else set(all_d["thai_name"])
    in_scope = housing["thai_name"].isin(sel)
    if st.session_state.get("f_outside", False) and not picked:
        in_scope |= housing["thai_name"].eq(dp.OUTSIDE_BKK)
    cams = cams_all[cams_all["thai_name"].isin(sel)]
    return SimpleNamespace(
        T=t, ALL_D=all_d, DET=det_all, CAMS=cams_all, HOUSING=housing, WEATHER=t["weather"],
        ROUTE_D=t["route_district"],
        CITY_MEDIAN=all_d[[c for c, _ in METRICS.values()]].median(),
        picked=picked, sel_names=sel, liveries=liveries, ptypes=ptypes,
        radius_m=st.session_state.get("f_radius", 200),
        bus_codes=[c for c, lbl in CODE_TO_LABEL.items() if lbl in liveries],
        D=all_d[all_d["thai_name"].isin(sel)].copy(),
        det=det_all[det_all["thai_name"].isin(sel) & det_all["livery_group"].isin(liveries)],
        cams=cams,
        hous=housing[in_scope & housing["type"].isin(ptypes)],
        name_to_en=dict(zip(all_d["thai_name"], all_d["district_en"])),
        name_to_label=dict(zip(all_d["thai_name"], all_d["label"])),
        cam_name=dict(zip(cams_all["camera_id"], cams_all["label"].str.slice(0, 60))),
    )
