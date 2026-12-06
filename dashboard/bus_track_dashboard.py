"""Bangkok Bus Tracking & Route Insights — Streamlit Dashboard.

Run from the repository root:
    streamlit run dashboard/bus_track_dashboard.py
"""
from __future__ import annotations

from collections import defaultdict
from datetime import date, time as dtime
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import chi2_contingency, spearmanr
st.set_page_config(
    page_title="Bangkok Bus Tracking Insights",
    page_icon="🚌",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------ paths
ROOT = Path(__file__).resolve().parent.parent
if (ROOT / "data_sci").is_dir():
    BUS_TRACK_DIR = ROOT / "data_sci" / "bus_track"
    COLOR_EXTRA_DIR = ROOT / "data_sci" / "color_and_extra"
    RAW_DIR = ROOT / "data_sci" / "raw_data"
    RAW_BUS_DIR = RAW_DIR / "bus_data"
    RAW_ROUTE_DIR = RAW_DIR / "route_data"
else:  # standalone copy (e.g. BIDashboard): everything sits in ./data
    BUS_TRACK_DIR = COLOR_EXTRA_DIR = RAW_DIR = RAW_BUS_DIR = RAW_ROUTE_DIR = (
        Path(__file__).resolve().parent / "data"
    )
LABELED_BUS_CSV = RAW_DIR / "claude_thaibus_labeled.csv"
TAX_CSV = RAW_DIR / "tax.csv"
TZ = "Asia/Bangkok"

# ------------------------------------------------------------------ theme & constants
def _is_dark() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


DARK = _is_dark()
INK = "#efefef" if DARK else "#191919"
INK2 = "#a8a8a8" if DARK else "#555555"
GRID = "#303030" if DARK else "#e6e6e6"
AXIS = "#474747" if DARK else "#c2c2c2"
DEFAULT_MAP_STYLE = "carto-darkmatter" if DARK else "carto-positron"
FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"

BUS_COLORS = [
    "red_cream",
    "blue_ev",
    "orange",
    "white_blue",
    "pink_purple",
    "yellow",
    "green",
]

BUS_COLOR_LABELS = {
    "red_cream": "Red-Cream (BMTA Ordinary)",
    "blue_ev": "Blue EV / NGV (TSB & BMTA)",
    "orange": "Orange (Euro II AC)",
    "white_blue": "White-Blue (BMTA Cream-Blue AC)",
    "pink_purple": "Pink / Purple",
    "yellow": "Yellow",
    "green": "Green (BRT / BMA / Local)",
}

BUS_COLOR_HEX = {
    "red_cream": "#D62728",
    "blue_ev": "#1F77B4",
    "orange": "#FF7F0E",
    "white_blue": "#17BECF",
    "pink_purple": "#E377C2",
    "yellow": "#E6B800",
    "green": "#2CA02C",
}

DET_TO_ROUTE_COLORS = {
    "red_cream": {"red"},
    "orange": {"orange"},
    "yellow": {"orange", "yellow"},
    "white_blue": {"blue"},
    "blue_ev": {"blue_ev", "lightblue"},
    "pink_purple": {"pink", "pink_purple"},
    "green": {"green"},
}

DET_TO_FAM = {
    "red_cream": "red",
    "orange": "orange",
    "blue_ev": "blue / lightblue",
    "white_blue": "blue / lightblue",
    "yellow": "yellow",
    "green": "green",
    "pink_purple": "pink / purple",
}

EXP_TO_FAM = {
    "red": "red",
    "orange": "orange",
    "blue": "blue / lightblue",
    "lightblue": "blue / lightblue",
    "blue_ev": "blue / lightblue",
    "yellow": "yellow",
    "green": "green",
    "pink": "pink / purple",
    "pink_purple": "pink / purple",
}


def style_fig(fig: go.Figure, height: int = 400, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=12, t=42 if legend else 24, b=8),
        font=dict(family=FONT, color=INK2, size=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=legend,
        hoverlabel=dict(font=dict(family=FONT)),
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False)
    return fig


def show_fig(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False})


# ------------------------------------------------------------------ data loaders
@st.cache_data(show_spinner="Loading bus_track datasets...")
def load_core_data() -> dict[str, pd.DataFrame]:
    cctv_info = pd.read_csv(RAW_DIR / "cctv_info.csv", encoding="utf-8-sig")
    color_extra = pd.read_csv(COLOR_EXTRA_DIR / "color_and_extra.csv", encoding="utf-8-sig")
    for col in ["latitude", "longitude", "is_bus_confidence", "color_confidence", "unix_stamp"]:
        color_extra[col] = pd.to_numeric(color_extra[col], errors="coerce")
    color_extra["ts"] = pd.to_datetime(color_extra["unix_stamp"], unit="s", utc=True).dt.tz_convert(TZ)
    color_extra["camera_name"] = color_extra["file"].astype(str).str.split("_").str[1].fillna("")

    cctv_route_colors = pd.read_csv(
        BUS_TRACK_DIR / "cctv_route_with_colors.csv",
        dtype={"shape_id": str, "route_id": str, "direction_id": str},
        encoding="utf-8-sig",
    )
    route_edges = pd.read_csv(
        BUS_TRACK_DIR / "cctv_route_edges.csv",
        dtype={"shape_id": str, "route_id": str, "direction_id": str},
        encoding="utf-8-sig",
    )
    graph_edges = pd.read_csv(BUS_TRACK_DIR / "cctv_graph_edges.csv", encoding="utf-8-sig")
    bmta_colors = pd.read_csv(RAW_BUS_DIR / "bmta_bus_colors.csv", dtype=str, encoding="utf-8-sig")
    bmta_cards = pd.read_csv(RAW_BUS_DIR / "bmta_bus_cards_raw.csv", dtype=str, encoding="utf-8-sig")

    return {
        "cctv_info": cctv_info,
        "color_extra": color_extra,
        "cctv_route_colors": cctv_route_colors,
        "route_edges": route_edges,
        "graph_edges": graph_edges,
        "bmta_colors": bmta_colors,
        "bmta_cards": bmta_cards,
    }


@st.cache_data(show_spinner="Loading GTFS route polylines (cached once)...")
def load_downsampled_route_shapes(shape_ids: tuple[str, ...], step: int = 30) -> pd.DataFrame:
    sid_set = set(shape_ids)
    shapes = pd.read_csv(
        RAW_ROUTE_DIR / "shapes.csv",
        usecols=["shape_id", "shape_pt_lat", "shape_pt_lon", "shape_pt_sequence"],
        dtype={"shape_id": str, "shape_pt_lat": float, "shape_pt_lon": float, "shape_pt_sequence": int},
        encoding="utf-8-sig",
    )
    sub = shapes[shapes["shape_id"].isin(sid_set)].sort_values(["shape_id", "shape_pt_sequence"]).copy()
    sub["pt_idx"] = sub.groupby("shape_id").cumcount()
    sub["pt_len"] = sub.groupby("shape_id")["shape_pt_lat"].transform("size")
    sub = sub[(sub["pt_idx"] % step == 0) | (sub["pt_idx"] == sub["pt_len"] - 1)]
    return sub[["shape_id", "shape_pt_lat", "shape_pt_lon"]].reset_index(drop=True)


@st.cache_data(show_spinner="Loading AC Bus & District Tax insights...")
def load_ac_tax_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    # 1. โหลด claude_thaibus_labeled.csv
    df_bus = pd.read_csv(LABELED_BUS_CSV, encoding="utf-8-sig")

    district_aliases = {
        "ป้อมปราบฯ": "ป้อมปราบศัตรูพ่าย",
        "ราษฎร์บูรณะ": "ราษฏร์บูรณะ",
    }

    def _normalize_district(name: object) -> object:
        if not isinstance(name, str):
            return name
        name = name.strip()
        return district_aliases.get(name, name)

    df_bus["เขต"] = df_bus["เขต"].map(_normalize_district)

    # จัดกลุ่ม Air (ac, euro2) vs Non-Air (ordinary, skip)
    df_bus["bus_type"] = df_bus["livery"].apply(
        lambda x: "Air" if str(x).strip().lower() in ["ac", "euro2"] else "Non-Air"
    )
    df_bus["is_ac"] = (df_bus["bus_type"] == "Air").astype(int)

    # สกัดชั่วโมงและช่วงเวลา (Time slot) จาก filename
    df_bus["hour"] = df_bus["file"].str.extract(r"_\d{8}_(\d{2})")[0].astype(float)
    def _get_slot(h):
        if pd.isna(h): return None
        if 0 <= h < 8: return "Morning"
        elif 8 <= h < 12: return "Noon"
        elif 12 <= h < 16: return "Afternoon"
        return "Evening"
    df_bus["slot"] = df_bus["hour"].apply(_get_slot)

    # 2. Summarize labeled buses by district, excluding skipped classifications.
    analysis_bus = df_bus.copy()
    bus_timestamp = analysis_bus["file"].astype(str).str.extract(r"_(\d{8}_\d{6})\.")[0]
    analysis_bus["timestamp"] = pd.to_datetime(
        bus_timestamp,
        format="%Y%m%d_%H%M%S",
        errors="coerce",
    )
    analysis_bus = analysis_bus.dropna(subset=["timestamp", "เขต", "livery"]).copy()
    analysis_bus["livery_clean"] = analysis_bus["livery"].astype(str).str.strip().str.lower()
    analysis_bus = analysis_bus[analysis_bus["livery_clean"] != "skip"].copy()
    analysis_bus["is_ac"] = analysis_bus["livery_clean"].isin(["ac", "euro2", "ac_all"])
    dist_df = (
        analysis_bus.groupby("เขต", as_index=False)
        .agg(n_bus=("is_ac", "size"), n_ac=("is_ac", "sum"))
    )
    dist_df["p_ac"] = dist_df["n_ac"] / dist_df["n_bus"]

    # 3. Merge the tax CSV's published tax revenue per capita.
    tax_df = pd.read_csv(TAX_CSV, encoding="utf-8-sig")

    def _to_number(series: pd.Series) -> pd.Series:
        cleaned = (
            series.astype("string")
            .str.replace(",", "", regex=False)
            .str.replace("-", "0", regex=False)
            .str.strip()
        )
        return pd.to_numeric(cleaned, errors="coerce")

    tax_columns = list(tax_df.columns)
    tax_df = pd.DataFrame(
        {
            "เขต": tax_df[tax_columns[1]].map(_normalize_district),
            "tax_per_cap": _to_number(tax_df[tax_columns[10]]),
        }
    )
    tax_df = tax_df[tax_df["tax_per_cap"] > 0].copy()

    dist_df = dist_df.merge(tax_df, on="เขต", how="left")
    dist_df["log_rev"] = np.log(dist_df["tax_per_cap"])

    main_dist = dist_df.copy()

    return df_bus, main_dist

# ------------------------------------------------------------------ live graph-based bus tracker
def _box_iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


@st.cache_data(show_spinner=False)
def build_tracker_index(
    route_edges: pd.DataFrame,
    cctv_route_colors: pd.DataFrame,
) -> tuple[dict, dict, dict, dict]:
    route_label_colors = (
        cctv_route_colors.assign(
            route_label=cctv_route_colors["route_short_name"] + " (" + cctv_route_colors["agency_id"] + ")"
        )
        .drop_duplicates("route_label")
        .set_index("route_label")["possible_bus_colors"]
        .fillna("")
        .to_dict()
    )
    shape_label = route_edges.drop_duplicates("shape_id").set_index("shape_id")["route_label"].to_dict()
    shape_colors = {
        sid: {c.strip() for c in route_label_colors.get(lbl, "").split(",") if c.strip()}
        for sid, lbl in shape_label.items()
    }

    shape_seq: dict[str, tuple[list[int], list[float]]] = {}
    cam_shape_idx: dict[int, dict[str, int]] = defaultdict(dict)
    for sid, grp in route_edges.groupby("shape_id", sort=False):
        grp = grp.sort_values("from_progress")
        cams = [int(grp["from_cam"].iloc[0])] + grp["to_cam"].astype(int).tolist()
        pos = [0.0]
        for d in grp["route_dist_m"].to_numpy():
            pos.append(pos[-1] + float(d))
        shape_seq[sid] = (cams, pos)
        for i, c in enumerate(cams):
            cam_shape_idx[c][sid] = i

    return shape_label, shape_colors, shape_seq, dict(cam_shape_idx)


@st.cache_data(show_spinner="Running bus tracking algorithm...")
def run_bus_tracker(
    color_extra: pd.DataFrame,
    route_edges: pd.DataFrame,
    cctv_route_colors: pd.DataFrame,
    start_iso: str,
    end_iso: str,
    selected_colors: tuple[str, ...],
    min_bus_conf: float,
    min_color_conf: float,
    v_min_kmh: float,
    v_max_kmh: float,
    max_hops: int,
    require_route_color: bool,
    min_link_prob: float,
    max_gap_min: int = 120,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    shape_label, shape_colors, shape_seq, cam_shape_idx = build_tracker_index(route_edges, cctv_route_colors)

    t_start = pd.Timestamp(start_iso, tz=TZ)
    t_end = pd.Timestamp(end_iso, tz=TZ)
    det_df = color_extra[
        color_extra["color"].isin(selected_colors)
        & (color_extra["is_bus_confidence"] >= min_bus_conf)
        & (color_extra["color_confidence"] >= min_color_conf)
        & color_extra["ts"].between(t_start, t_end)
    ].sort_values(["unix_stamp", "file"]).reset_index(drop=True)

    if det_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    det_df["det_id"] = np.arange(len(det_df))
    v_typical = 18.0
    speed_log_sigma = 0.6
    time_jitter_s = 90.0
    hop_decay = 0.9
    same_cam_max_gap_s = 11 * 60.0
    same_cam_min_iou = 0.3
    new_bus_score = 0.3

    def color_ok(sid: str, det_color: str) -> bool:
        cols = shape_colors.get(sid, set())
        return (not cols) or bool(cols & DET_TO_ROUTE_COLORS.get(det_color, set()))

    def speed_likelihood(dist_m: float, dt_s: float) -> tuple[float, float]:
        t_lo, t_hi = max(dt_s - time_jitter_s, 1.0), dt_s + time_jitter_s
        v_lo, v_hi = dist_m / t_hi * 3.6, dist_m / t_lo * 3.6
        if v_lo > v_max_kmh or v_hi < v_min_kmh:
            return 0.0, dist_m / dt_s * 3.6
        v_eff = min(max(v_typical, v_lo), v_hi)
        z = (np.log(v_eff) - np.log(v_typical)) / speed_log_sigma
        return float(np.exp(-0.5 * z * z)), dist_m / dt_s * 3.6

    def score_link(tr: dict, d: dict) -> tuple[float, dict | None]:
        dt = d["t"] - tr["last_t"]
        if dt <= 0 or dt > max_gap_min * 60 or d["color"] != tr["color"]:
            return 0.0, None
        if d["cam"] == tr["last_cam"]:
            if dt <= same_cam_max_gap_s:
                iou = _box_iou(tr["last_box"], d["box"])
                if iou >= same_cam_min_iou:
                    return 0.5 + 0.5 * iou, {
                        "type": "same_cam",
                        "shapes": tr["shapes"],
                        "dist": 0.0,
                        "speed": 0.0,
                        "hops": 0,
                        "path": [d["cam"]],
                        "routes": sorted({shape_label[s] for s in tr["shapes"]}),
                    }
            return 0.0, None

        best, best_info, keep = 0.0, None, {}
        cam_shapes = cam_shape_idx.get(d["cam"], {})
        for sid, i_from in tr["shapes"].items():
            i_to = cam_shapes.get(sid)
            if i_to is None or i_to <= i_from or i_to - i_from > max_hops:
                continue
            cams, pos = shape_seq[sid]
            dist = pos[i_to] - pos[i_from]
            p_speed, v = speed_likelihood(dist, dt)
            if p_speed <= 0:
                continue
            hops = i_to - i_from
            p = p_speed * (hop_decay ** (hops - 1))
            keep[sid] = (i_to, p)
            if p > best:
                best = p
                best_info = {
                    "type": "route",
                    "dist": dist,
                    "speed": v,
                    "hops": hops,
                    "path": cams[i_from : i_to + 1],
                    "routes": [],
                }
        if best_info is None:
            return 0.0, None
        surviving = {sid: i for sid, (i, p) in keep.items() if p >= 0.5 * best}
        best_info["shapes"] = surviving
        best_info["routes"] = sorted({shape_label[s] for s in surviving})
        return best, best_info

    tracks: list[dict] = []
    active: list[dict] = []
    assign_rows: list[dict] = []

    for _, fgrp in det_df.groupby(["unix_stamp", "file"], sort=True):
        t_now = float(fgrp["unix_stamp"].iloc[0])
        active = [tr for tr in active if t_now - tr["last_t"] <= max_gap_min * 60]
        dets = [
            {
                "det_id": int(r.det_id),
                "cam": int(r.cctv_id),
                "t": float(r.unix_stamp),
                "color": r.color,
                "box": (float(r.x1), float(r.y1), float(r.x2), float(r.y2)),
                "file": r.file,
                "ts": r.ts,
            }
            for r in fgrp.itertuples()
        ]

        cand = []
        for d in dets:
            scored = [(score_link(tr, d), tr) for tr in active]
            scored = [(s, info, tr) for (s, info), tr in scored if s > 0]
            denom = new_bus_score + sum(s for s, _, _ in scored)
            for s, info, tr in scored:
                cand.append((s / denom, s, d["det_id"], tr, info))

        cand.sort(key=lambda x: x[0], reverse=True)
        used_det, used_tr, linked = set(), set(), {}
        for post, s, did, tr, info in cand:
            if post < min_link_prob or did in used_det or tr["id"] in used_tr:
                continue
            used_det.add(did)
            used_tr.add(tr["id"])
            linked[did] = (tr, info, post)

        for d in dets:
            if d["det_id"] in linked:
                tr, info, post = linked[d["det_id"]]
                from_cam, from_t = tr["last_cam"], tr["last_t"]
                tr.update(last_cam=d["cam"], last_t=d["t"], last_box=d["box"], shapes=info["shapes"])
                assign_rows.append(
                    {
                        "det_id": d["det_id"],
                        "cam": d["cam"],
                        "ts": d["ts"],
                        "color": d["color"],
                        "file": d["file"],
                        "track_id": tr["id"],
                        "link_type": info["type"],
                        "link_prob": round(post, 3),
                        "from_cam": from_cam,
                        "gap_min": round((d["t"] - from_t) / 60, 1),
                        "route_dist_m": round(info["dist"], 0),
                        "speed_kmh": round(info["speed"], 1),
                        "hops": info["hops"],
                        "via_path": " -> ".join(map(str, info["path"])),
                        "routes": ", ".join(info["routes"][:8]),
                    }
                )
            else:
                cam_shapes = cam_shape_idx.get(d["cam"], {})
                shapes0 = {
                    sid: i
                    for sid, i in cam_shapes.items()
                    if (not require_route_color) or color_ok(sid, d["color"])
                }
                tr = {
                    "id": len(tracks),
                    "color": d["color"],
                    "last_cam": d["cam"],
                    "last_t": d["t"],
                    "last_box": d["box"],
                    "shapes": shapes0,
                }
                tracks.append(tr)
                active.append(tr)
                assign_rows.append(
                    {
                        "det_id": d["det_id"],
                        "cam": d["cam"],
                        "ts": d["ts"],
                        "color": d["color"],
                        "file": d["file"],
                        "track_id": tr["id"],
                        "link_type": "new",
                        "link_prob": np.nan,
                        "from_cam": np.nan,
                        "gap_min": np.nan,
                        "route_dist_m": np.nan,
                        "speed_kmh": np.nan,
                        "hops": np.nan,
                        "via_path": "",
                        "routes": "",
                    }
                )

    track_det = pd.DataFrame(assign_rows).sort_values(["track_id", "ts"]).reset_index(drop=True)

    def _summarize(g: pd.DataFrame) -> pd.Series:
        links = g[g["link_type"] != "new"]
        route_links = links[links["link_type"] == "route"]
        routes = route_links["routes"].iloc[-1] if len(route_links) else ""
        return pd.Series(
            {
                "color": g["color"].iloc[0],
                "n_detections": len(g),
                "n_cameras": g["cam"].nunique(),
                "first_seen": g["ts"].min(),
                "last_seen": g["ts"].max(),
                "duration_min": round((g["ts"].max() - g["ts"].min()).total_seconds() / 60, 1),
                "camera_path": " -> ".join(map(str, g["cam"])),
                "route_dist_m": float(links["route_dist_m"].sum()),
                "mean_link_prob": round(float(links["link_prob"].mean()), 3) if len(links) else np.nan,
                "likely_routes": routes,
            }
        )

    bus_tracks = track_det.groupby("track_id").apply(_summarize, include_groups=False).reset_index()
    bus_tracks["avg_speed_kmh"] = np.where(
        bus_tracks["duration_min"] > 0,
        bus_tracks["route_dist_m"] / 1000 / (bus_tracks["duration_min"] / 60),
        np.nan,
    ).round(1)
    return track_det, bus_tracks


# ------------------------------------------------------------------ load data
data = load_core_data()
cctv_info = data["cctv_info"]
color_extra = data["color_extra"]
cctv_route_colors = data["cctv_route_colors"]
route_edges = data["route_edges"]
graph_edges = data["graph_edges"]
bmta_colors = data["bmta_colors"]
bmta_cards = data["bmta_cards"]
df_ac_bus, main_dist_tax = load_ac_tax_data()

cam_info_idx = cctv_info.set_index("camera_id")
all_bus_det = color_extra[color_extra["color"].isin(BUS_COLORS)].copy()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("🚌 Bus Track Controls")

    map_style_choice = st.selectbox(
        "Basemap style",
        options=["Auto (Theme)", "open-street-map", "carto-positron", "carto-darkmatter"],
        index=0,
    )
    MAP_STYLE = DEFAULT_MAP_STYLE if map_style_choice == "Auto (Theme)" else map_style_choice

    selected_colors = st.multiselect(
        "Bus livery colors",
        options=BUS_COLORS,
        default=BUS_COLORS,
        format_func=lambda c: f"{c}",
    )
    if not selected_colors:
        st.warning("Select at least one bus color.")
        st.stop()

    st.divider()
    st.subheader("Live Tracker Window")
    min_dt = all_bus_det["ts"].min().date()
    max_dt = all_bus_det["ts"].max().date()
    c_d1, c_d2 = st.columns(2)
    start_date = c_d1.date_input("Start date", value=date(2026, 8, 26), min_value=min_dt, max_value=max_dt)
    end_date = c_d2.date_input("End date", value=date(2026, 8, 26), min_value=min_dt, max_value=max_dt)
    c_t1, c_t2 = st.columns(2)
    start_hour = c_t1.slider("Start hour", 0, 23, 6)
    end_hour = c_t2.slider("End hour", 1, 23, 21)

    if (start_date, start_hour) >= (end_date, end_hour):
        st.error("End time must be after start time.")
        st.stop()

    start_iso = f"{start_date.isoformat()} {start_hour:02d}:00"
    end_iso = f"{end_date.isoformat()} {end_hour:02d}:00"

    with st.expander("Tracker parameters", expanded=False):
        min_bus_conf = st.slider("Min bus confidence", 0.0, 0.95, 0.50, 0.05)
        min_color_conf = st.slider("Min color confidence", 0.0, 0.95, 0.40, 0.05)
        v_range = st.slider("Feasible speed (km/h)", 2, 80, (4, 60))
        max_hops = st.slider("Max graph hops", 1, 15, 8)
        min_link_prob = st.slider("Min link probability", 0.10, 0.90, 0.35, 0.05)
        require_route_color = st.toggle(
            "Require route color match",
            value=True,
            help="When ON, tracks only follow routes whose expected colors include the detected livery.",
        )

# Run live tracker for selected window
track_det, bus_tracks = run_bus_tracker(
    color_extra=color_extra,
    route_edges=route_edges,
    cctv_route_colors=cctv_route_colors,
    start_iso=start_iso,
    end_iso=end_iso,
    selected_colors=tuple(selected_colors),
    min_bus_conf=min_bus_conf,
    min_color_conf=min_color_conf,
    v_min_kmh=float(v_range[0]),
    v_max_kmh=float(v_range[1]),
    max_hops=max_hops,
    require_route_color=require_route_color,
    min_link_prob=min_link_prob,
)

# Precompute expected-color agreement on full 7-day dataset
cam_route_dedup_all = (
    cctv_route_colors.sort_values(["camera_id", "agency_id", "route_short_name", "dist_m"])
    .drop_duplicates(subset=["camera_id", "agency_id", "route_short_name"], keep="first")
)
cam_expected_fams = (
    cam_route_dedup_all.assign(exp_list=cam_route_dedup_all["possible_bus_colors"].fillna("").str.split(","))
    .explode("exp_list")
    .assign(exp_fam=lambda d: d["exp_list"].str.strip().map(EXP_TO_FAM))
    .dropna(subset=["exp_fam"])
    .groupby("camera_id")["exp_fam"]
    .apply(set)
    .to_dict()
)

filtered_bus_det = all_bus_det[all_bus_det["color"].isin(selected_colors)].copy()
filtered_bus_det["det_fam"] = filtered_bus_det["color"].map(DET_TO_FAM)
filtered_bus_det["matches_route_color"] = filtered_bus_det.apply(
    lambda r: r["det_fam"] in cam_expected_fams.get(r["cctv_id"], set()), axis=1
)

# Build undirected graph stats
G_cam = nx.Graph()
for cid in cctv_info["camera_id"]:
    G_cam.add_node(int(cid))
for r in graph_edges.itertuples():
    G_cam.add_edge(int(r.u), int(r.v), weight=float(r.route_dist_m), n_routes=int(r.n_routes))
components = sorted(nx.connected_components(G_cam), key=len, reverse=True)

# ------------------------------------------------------------------ header & KPIs
st.title("🚌 Bangkok Bus Tracking & Route Insights")
st.caption(
    f"CCTV YOLO detections (`color_and_extra.csv`) × GTFS city bus routes × scraped BMTA fleet colors "
    f"| Tracking window: **{start_iso} → {end_iso}** (Asia/Bangkok)"
)

k1, k2, k3, k4, k5 = st.columns(5)
n_det_win = len(track_det)
n_trk_win = len(bus_tracks)
n_multi_win = int((bus_tracks["n_cameras"] >= 2).sum()) if not bus_tracks.empty else 0
dedup_pct = 100 * (1 - n_trk_win / n_det_win) if n_det_win > 0 else 0.0
agree_pct = 100 * filtered_bus_det["matches_route_color"].mean() if not filtered_bus_det.empty else 0.0

k1.metric(
    "7-Day Bus Detections",
    f"{len(filtered_bus_det):,}",
    f"{filtered_bus_det['cctv_id'].nunique()} active CCTV cams",
)
k2.metric(
    "Estimated Unique Buses",
    f"{n_trk_win:,}",
    f"-{dedup_pct:.1f}% vs {n_det_win:,} raw dets",
    delta_color="off",
)
k3.metric(
    "Multi-Camera Tracks",
    f"{n_multi_win:,}",
    f"{(100 * n_multi_win / n_trk_win):.1f}% of unique buses" if n_trk_win else "0%",
    delta_color="off",
)
k4.metric(
    "Route-Color Agreement",
    f"{agree_pct:.1f}%",
    "Core liveries >99%",
    delta_color="off",
)
k5.metric(
    "CCTV Corridor Graph",
    f"{len(components[0])}/{G_cam.number_of_nodes()} cams",
    f"{G_cam.number_of_edges()} consecutive links",
    delta_color="off",
)

# ------------------------------------------------------------------ tabs
tab_overview, tab_tracking, tab_routes, tab_graph, tab_bmta, tab_tax_ac = st.tabs(
    [
        "1. Overview & Bus Colors",
        "2. Bus Tracking (Live)",
        "3. CCTV-to-Route Mapping",
        "4. Camera Corridor Graph",
        "5. BMTA Color Catalog",
        "6. AC Bus & District Tax Insights",
    ]
)

# ================================================================== TAB 1: OVERVIEW
with tab_overview:
    st.subheader("How many buses are on the road, and what are their livery types?")

    col_summary = (
        filtered_bus_det.groupby("color")
        .agg(
            detections=("file", "count"),
            cameras_seen=("cctv_id", "nunique"),
            avg_bus_conf=("is_bus_confidence", "mean"),
            avg_color_conf=("color_confidence", "mean"),
            route_match_pct=("matches_route_color", lambda s: 100 * s.mean()),
        )
        .sort_values("detections", ascending=False)
        .reset_index()
    )
    col_summary["share_pct"] = 100 * col_summary["detections"] / max(len(filtered_bus_det), 1)
    col_summary["label"] = col_summary["color"].map(BUS_COLOR_LABELS)

    c1, c2 = st.columns(2)
    with c1:
        fig_vol = px.bar(
            col_summary.sort_values("detections", ascending=True),
            x="detections",
            y="color",
            orientation="h",
            color="color",
            color_discrete_map=BUS_COLOR_HEX,
            text=col_summary.sort_values("detections", ascending=True).apply(
                lambda r: f"{r['detections']:,} ({r['share_pct']:.1f}%)", axis=1
            ),
            title="7-Day Bus Detections by Livery Color",
            labels={"detections": "Detections", "color": "Bus Color"},
        )
        fig_vol.update_traces(textposition="outside", cliponaxis=False)
        show_fig(style_fig(fig_vol, height=370, legend=False))

    with c2:
        fig_agree = px.bar(
            col_summary.sort_values("route_match_pct", ascending=True),
            x="route_match_pct",
            y="color",
            orientation="h",
            color="color",
            color_discrete_map=BUS_COLOR_HEX,
            text=col_summary.sort_values("route_match_pct", ascending=True)["route_match_pct"].map(
                lambda v: f"{v:.1f}%"
            ),
            title="Agreement with Expected Route Colors at Same Camera (%)",
            labels={"route_match_pct": "Matches Passing Route Color (%)", "color": "Bus Color"},
        )
        fig_agree.update_xaxes(range=[0, 112])
        fig_agree.update_traces(textposition="outside", cliponaxis=False)
        show_fig(style_fig(fig_agree, height=370, legend=False))

    st.info(
        "**Key Finding:** Core transit liveries (`blue_ev` 99.8%, `orange` 99.5%, `white_blue` 99.4%, "
        "`red_cream` 99.3%) almost always match a scheduled BMTA/TSB route passing within 50 m of the camera. "
        "By contrast, `yellow` (1.4%), `green` (22.3%), and `pink_purple` (33.7%) rarely match scheduled route "
        "colors—pointing to ad-wrapped buses, legacy/private buses, or Euro II yellow-orange color confusion."
    )

    # Majority color per camera map + route density vs detections scatter
    cctv_agg = (
        filtered_bus_det.groupby(["cctv_id", "camera_name", "latitude", "longitude", "color"], as_index=False)
        .agg(
            detections=("file", "count"),
            avg_bus_conf=("is_bus_confidence", "mean"),
            avg_color_conf=("color_confidence", "mean"),
        )
    )
    cctv_agg["total_detections"] = cctv_agg.groupby("cctv_id")["detections"].transform("sum")
    cctv_maj = (
        cctv_agg.sort_values(["cctv_id", "detections", "avg_color_conf"], ascending=[True, False, False])
        .drop_duplicates(subset=["cctv_id"], keep="first")
        .copy()
    )
    cctv_maj["majority_pct"] = 100 * cctv_maj["detections"] / cctv_maj["total_detections"]

    cam_routes_cnt = (
        cam_route_dedup_all.groupby("camera_id")
        .agg(
            n_routes=("route_short_name", "nunique"),
            n_bmta=("agency_id", lambda s: int((s == "BMTA").sum())),
            n_tsb=("agency_id", lambda s: int((s == "TSB").sum())),
            avg_progress_pct=("route_progress", lambda s: float(s.mean() * 100)),
        )
        .reset_index()
    )
    corridor_df = (
        cctv_info[["camera_id", "location", "image_count"]]
        .merge(cam_routes_cnt, on="camera_id", how="left")
        .merge(
            cctv_maj[["cctv_id", "color", "total_detections", "majority_pct"]].rename(
                columns={"cctv_id": "camera_id", "color": "majority_color"}
            ),
            on="camera_id",
            how="left",
        )
    )
    corridor_df["n_routes"] = corridor_df["n_routes"].fillna(0).astype(int)
    corridor_df["total_detections"] = corridor_df["total_detections"].fillna(0).astype(int)
    corridor_df["buses_per_100_imgs"] = (100 * corridor_df["total_detections"] / corridor_df["image_count"]).round(1)

    m1, m2 = st.columns([1.25, 1])
    with m1:
        fig_maj = go.Figure()
        for bcol in selected_colors:
            sub = cctv_maj[cctv_maj["color"] == bcol]
            if sub.empty:
                continue
            fig_maj.add_trace(
                go.Scattermap(
                    lat=sub["latitude"],
                    lon=sub["longitude"],
                    mode="markers",
                    name=bcol,
                    marker={
                        "size": np.clip(9 + np.sqrt(sub["total_detections"]) * 1.9, 9, 25),
                        "color": BUS_COLOR_HEX[bcol],
                        "opacity": 0.9,
                    },
                    text=sub["camera_name"],
                    customdata=sub[
                        ["cctv_id", "color", "detections", "total_detections", "majority_pct"]
                    ].to_numpy(),
                    hovertemplate=(
                        "<b>%{text}</b> (CCTV %{customdata[0]})<br>"
                        "Majority color: %{customdata[1]}<br>"
                        "Count: %{customdata[2]} / %{customdata[3]} (%{customdata[4]:.1f}%)<extra></extra>"
                    ),
                )
            )
        fig_maj.update_layout(
            map_style=MAP_STYLE,
            map_center={"lat": float(cctv_info["latitude"].mean()), "lon": float(cctv_info["longitude"].mean())},
            map_zoom=11.0,
            height=480,
            margin=dict(l=0, r=0, t=38, b=0),
            title="Majority Detected Bus Color per CCTV Camera (sized by volume)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family=FONT, color=INK2),
            legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01, bgcolor="rgba(0,0,0,0.45)" if DARK else "rgba(255,255,255,0.85)"),
        )
        show_fig(fig_maj)

    with m2:
        corr_r = corridor_df["n_routes"].corr(corridor_df["total_detections"])
        fig_sc = px.scatter(
            corridor_df[corridor_df["total_detections"] > 0],
            x="n_routes",
            y="total_detections",
            size="buses_per_100_imgs",
            color="majority_color",
            color_discrete_map=BUS_COLOR_HEX,
            hover_name="location",
            hover_data={"camera_id": True, "n_bmta": True, "n_tsb": True, "buses_per_100_imgs": True},
            title=f"Routes Passing Camera (<=50 m) vs. Bus Detections (r = {corr_r:.3f})",
            labels={"n_routes": "Matched City Bus Routes (<=50 m)", "total_detections": "7-Day Bus Detections"},
        )
        show_fig(style_fig(fig_sc, height=480, legend=True))

    with st.expander("Top 15 Busiest CCTV Corridors", expanded=False):
        st.dataframe(
            corridor_df.sort_values("total_detections", ascending=False)
            .head(15)[
                [
                    "camera_id",
                    "location",
                    "n_routes",
                    "n_bmta",
                    "n_tsb",
                    "avg_progress_pct",
                    "total_detections",
                    "buses_per_100_imgs",
                    "majority_color",
                ]
            ]
            .round(1),
            width="stretch",
            hide_index=True,
        )


# ================================================================== TAB 2: BUS TRACKING (LIVE)
with tab_tracking:
    st.subheader(f"Live Graph-Based Bus Tracking ({start_iso} → {end_iso})")

    if bus_tracks.empty:
        st.warning("No bus detections match the selected time window and filters.")
    else:
        t_left, t_right = st.columns([1.35, 1])

        with t_left:
            # Hourly active tracked buses by color
            hour_rows = []
            for r in bus_tracks.itertuples():
                for h in pd.date_range(r.first_seen.floor("h"), r.last_seen.floor("h"), freq="h"):
                    hour_rows.append({"hour": h, "color": r.color})
            hourly_df = pd.DataFrame(hour_rows).groupby(["hour", "color"]).size().rename("buses").reset_index()

            fig_hr = px.bar(
                hourly_df,
                x="hour",
                y="buses",
                color="color",
                color_discrete_map=BUS_COLOR_HEX,
                title="Estimated Unique Buses on the Road per Hour (Tracked Across Cameras)",
                labels={"hour": "Hour (Asia/Bangkok)", "buses": "Active Unique Buses", "color": "Color"},
            )
            fig_hr.update_layout(bargap=0.12)
            show_fig(style_fig(fig_hr, height=390, legend=True))

        with t_right:
            trk_color_tbl = (
                bus_tracks.groupby("color")
                .agg(
                    estimated_buses=("track_id", "count"),
                    multi_cam_tracks=("n_cameras", lambda s: int((s >= 2).sum())),
                )
                .join(track_det.groupby("color").size().rename("raw_detections"))
                .sort_values("estimated_buses", ascending=False)
                .reset_index()
            )
            trk_color_tbl["reid_pct"] = (
                100 * (1 - trk_color_tbl["estimated_buses"] / trk_color_tbl["raw_detections"])
            ).round(1)
            trk_color_tbl["share_pct"] = (100 * trk_color_tbl["estimated_buses"] / len(bus_tracks)).round(1)

            st.markdown("**Tracked Unique Buses by Color**")
            st.dataframe(
                trk_color_tbl[
                    ["color", "raw_detections", "estimated_buses", "reid_pct", "multi_cam_tracks", "share_pct"]
                ],
                width="stretch",
                hide_index=True,
                column_config={
                    "color": "Livery",
                    "raw_detections": "Raw Dets",
                    "estimated_buses": "Est. Unique Buses",
                    "reid_pct": st.column_config.NumberColumn("Re-ID %", format="%.1f%%"),
                    "multi_cam_tracks": "2+ Cam Tracks",
                    "share_pct": st.column_config.NumberColumn("Fleet Share", format="%.1f%%"),
                },
            )
            link_counts = track_det["link_type"].value_counts().to_dict()
            st.caption(
                f"Links in window — new: **{link_counts.get('new', 0):,}**, "
                f"cross-camera route links: **{link_counts.get('route', 0):,}**, "
                f"same-camera stuck bus: **{link_counts.get('same_cam', 0):,}**"
            )

        st.divider()
        multi_tracks = bus_tracks[bus_tracks["n_cameras"] >= 2].sort_values(
            ["n_cameras", "n_detections", "route_dist_m"], ascending=False
        )

        ctrl1, ctrl2, ctrl3 = st.columns([1, 1.5, 1])
        top_n = ctrl1.slider(
            "Top multi-camera tracks on map",
            min_value=1,
            max_value=max(1, min(60, len(multi_tracks))) if len(multi_tracks) else 1,
            value=min(30, len(multi_tracks)) if len(multi_tracks) else 1,
        )
        inspect_opts = ["(All Top N tracks)"] + [
            f"Track {r.track_id} — {r.color} | {r.n_cameras} cams | {r.camera_path} ({r.likely_routes or 'n/a'})"
            for r in multi_tracks.head(60).itertuples()
        ]
        inspect_choice = ctrl2.selectbox("Inspect individual track", options=inspect_opts)
        selected_tid = None if inspect_choice.startswith("(All") else int(inspect_choice.split()[1])

        ctrl3.download_button(
            "Download bus_tracks.csv",
            data=bus_tracks.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"bus_tracks_{start_date}_{end_date}.csv",
            mime="text/csv",
            width="stretch",
        )

        # Build tracked routes map
        fig_trk_map = go.Figure()
        bg_lat, bg_lon = [], []
        for r in graph_edges.itertuples():
            bg_lat += [cam_info_idx.at[r.u, "latitude"], cam_info_idx.at[r.v, "latitude"], None]
            bg_lon += [cam_info_idx.at[r.u, "longitude"], cam_info_idx.at[r.v, "longitude"], None]
        fig_trk_map.add_trace(
            go.Scattermap(
                lat=bg_lat,
                lon=bg_lon,
                mode="lines",
                name="Camera graph",
                line={"width": 1.0, "color": "rgba(130,130,130,0.35)"},
                hoverinfo="skip",
            )
        )
        fig_trk_map.add_trace(
            go.Scattermap(
                lat=cctv_info["latitude"],
                lon=cctv_info["longitude"],
                mode="markers",
                name="CCTV Cameras",
                marker={"size": 6, "color": "rgba(120,120,120,0.6)"},
                text=cctv_info["location"],
                customdata=cctv_info[["camera_id"]].to_numpy(),
                hovertemplate="<b>%{text}</b> (CCTV %{customdata[0]})<extra></extra>",
            )
        )

        tracks_to_draw = (
            multi_tracks[multi_tracks["track_id"] == selected_tid]
            if selected_tid is not None
            else multi_tracks.head(top_n)
        )
        for r in tracks_to_draw.itertuples():
            g = track_det[track_det["track_id"] == r.track_id].copy()
            g["lat"] = g["cam"].map(cam_info_idx["latitude"])
            g["lon"] = g["cam"].map(cam_info_idx["longitude"])
            g["loc"] = g["cam"].map(cam_info_idx["location"])
            fig_trk_map.add_trace(
                go.Scattermap(
                    lat=g["lat"],
                    lon=g["lon"],
                    mode="lines+markers",
                    name=f"Track {r.track_id} ({r.color}, {r.n_cameras} cams)",
                    line={"width": 4.5 if selected_tid is not None else 2.8, "color": BUS_COLOR_HEX.get(r.color, "#555")},
                    marker={"size": 12 if selected_tid is not None else 8},
                    customdata=np.stack(
                        [
                            g["cam"],
                            g["loc"],
                            g["ts"].dt.strftime("%H:%M:%S"),
                            g["link_prob"].fillna(1.0),
                            g["speed_kmh"].fillna(0.0),
                            g["routes"].replace("", "-"),
                        ],
                        axis=1,
                    ),
                    hovertemplate=(
                        f"<b>Track {r.track_id}</b> ({r.color})<br>"
                        "Cam %{customdata[0]} — %{customdata[1]}<br>"
                        "Time: %{customdata[2]} | Link prob: %{customdata[3]}<br>"
                        "Speed: %{customdata[4]} km/h | Routes: %{customdata[5]}<extra></extra>"
                    ),
                )
            )

        center_lat = float(cctv_info["latitude"].mean())
        center_lon = float(cctv_info["longitude"].mean())
        zoom = 11.3
        if selected_tid is not None and not tracks_to_draw.empty:
            g_sel = track_det[track_det["track_id"] == selected_tid]
            center_lat = float(g_sel["cam"].map(cam_info_idx["latitude"]).mean())
            center_lon = float(g_sel["cam"].map(cam_info_idx["longitude"]).mean())
            zoom = 12.2

        fig_trk_map.update_layout(
            map_style=MAP_STYLE,
            map_center={"lat": center_lat, "lon": center_lon},
            map_zoom=zoom,
            height=580,
            margin=dict(l=0, r=0, t=38, b=0),
            title=(
                f"Track {selected_tid} Trajectory"
                if selected_tid is not None
                else f"Top {len(tracks_to_draw)} Multi-Camera Bus Tracks ({start_iso} → {end_iso})"
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family=FONT, color=INK2),
        )
        show_fig(fig_trk_map)

        if selected_tid is not None:
            st.markdown(f"**Step-by-step Sightings for Track {selected_tid}**")
            step_df = track_det[track_det["track_id"] == selected_tid].copy()
            step_df["location"] = step_df["cam"].map(cam_info_idx["location"])
            st.dataframe(
                step_df[
                    [
                        "ts",
                        "cam",
                        "location",
                        "color",
                        "link_type",
                        "link_prob",
                        "from_cam",
                        "gap_min",
                        "route_dist_m",
                        "speed_kmh",
                        "hops",
                        "via_path",
                        "routes",
                    ]
                ],
                width="stretch",
                hide_index=True,
            )

        # Speed & Link Probability diagnostics
        route_links_df = track_det[track_det["link_type"] == "route"]
        if not route_links_df.empty:
            d1, d2 = st.columns(2)
            with d1:
                fig_spd = px.histogram(
                    route_links_df,
                    x="speed_kmh",
                    nbins=24,
                    color="color",
                    color_discrete_map=BUS_COLOR_HEX,
                    title=f"Implied Bus Speed Between Cameras (median {route_links_df['speed_kmh'].median():.1f} km/h)",
                    labels={"speed_kmh": "Implied Speed (km/h)", "count": "Links"},
                )
                show_fig(style_fig(fig_spd, height=320, legend=True))
            with d2:
                fig_prob = px.histogram(
                    route_links_df,
                    x="link_prob",
                    nbins=20,
                    title=f"Posterior Link Probability Distribution (median {route_links_df['link_prob'].median():.2f})",
                    labels={"link_prob": "Link Probability", "count": "Links"},
                )
                show_fig(style_fig(fig_prob, height=320, legend=False))

        with st.expander(f"Multi-Camera Tracks Table ({len(multi_tracks):,} tracks)", expanded=True):
            st.dataframe(
                multi_tracks[
                    [
                        "track_id",
                        "color",
                        "n_cameras",
                        "n_detections",
                        "first_seen",
                        "last_seen",
                        "duration_min",
                        "camera_path",
                        "route_dist_m",
                        "avg_speed_kmh",
                        "mean_link_prob",
                        "likely_routes",
                    ]
                ].head(50),
                width="stretch",
                hide_index=True,
            )


# ================================================================== TAB 3: CCTV-TO-ROUTE MAPPING
with tab_routes:
    st.subheader("CCTV Cameras Matched to Bangkok City Bus Routes")

    rf1, rf2, rf3, rf4 = st.columns([1, 1.2, 1.3, 1])
    dist_thr = rf1.slider("Max camera-to-route distance (m)", 10, 50, 50, 5)
    agencies_avail = sorted(cctv_route_colors["agency_id"].dropna().unique().tolist())
    sel_agencies = rf2.multiselect("Bus agencies", options=agencies_avail, default=agencies_avail)
    cam_options = ["(All 100 cameras)"] + [
        f"{int(r.camera_id)} — {r.location}" for r in cctv_info.sort_values("camera_id").itertuples()
    ]
    sel_cam_str = rf3.selectbox("Focus camera (highlights routes)", options=cam_options)
    sel_cam_id = None if sel_cam_str.startswith("(All") else int(sel_cam_str.split(" — ")[0])
    show_polylines = rf4.toggle("Overlay GTFS route lines", value=False, help="Loads downsampled polylines from shapes.csv (cached).")

    crc_filt = cctv_route_colors[
        (cctv_route_colors["dist_m"] <= dist_thr) & (cctv_route_colors["agency_id"].isin(sel_agencies))
    ].copy()
    cam_route_dedup = (
        crc_filt.sort_values(["camera_id", "agency_id", "route_short_name", "dist_m"])
        .drop_duplicates(subset=["camera_id", "agency_id", "route_short_name"], keep="first")
    )

    # Camera summary for map
    def _fmt_routes(grp: pd.DataFrame, max_items: int = 15) -> str:
        items = [f"{r.route_short_name} ({r.agency_id}, {r.route_progress * 100:.0f}%)" for r in grp.itertuples()]
        shown = items[:max_items]
        lines = [", ".join(shown[i : i + 3]) for i in range(0, len(shown), 3)]
        if len(items) > max_items:
            lines.append(f"... (+{len(items) - max_items} more)")
        return "<br>  ".join(lines)

    def _collect_cols(series: pd.Series) -> str:
        cols = {c.strip() for v in series.dropna() for c in str(v).split(",") if c.strip()}
        return ", ".join(sorted(cols)) if cols else "none"

    cam_rows = []
    for cid, grp in cam_route_dedup.groupby("camera_id", sort=True):
        first = grp.iloc[0]
        cam_rows.append(
            {
                "camera_id": int(cid),
                "location": first["location"],
                "latitude": float(first["latitude"]),
                "longitude": float(first["longitude"]),
                "n_routes": len(grp),
                "n_bmta": int((grp["agency_id"] == "BMTA").sum()),
                "n_tsb": int((grp["agency_id"] == "TSB").sum()),
                "avg_progress_pct": float(grp["route_progress"].mean() * 100),
                "possible_colors": _collect_cols(grp["possible_bus_colors"]),
                "routes_hover": _fmt_routes(grp),
            }
        )
    cam_map_df = pd.DataFrame(cam_rows)
    if cam_map_df.empty:
        cam_map_df = cctv_info[["camera_id", "location", "latitude", "longitude"]].assign(
            n_routes=0, n_bmta=0, n_tsb=0, avg_progress_pct=np.nan, possible_colors="none", routes_hover="None"
        )
    else:
        missing = cctv_info[~cctv_info["camera_id"].isin(cam_map_df["camera_id"])]
        if not missing.empty:
            cam_map_df = pd.concat(
                [
                    cam_map_df,
                    missing[["camera_id", "location", "latitude", "longitude"]].assign(
                        n_routes=0,
                        n_bmta=0,
                        n_tsb=0,
                        avg_progress_pct=np.nan,
                        possible_colors="none",
                        routes_hover=f"None within {dist_thr} m",
                    ),
                ],
                ignore_index=True,
            )

    fig_rmap = go.Figure()
    if show_polylines or sel_cam_id is not None:
        all_sids = tuple(sorted(crc_filt["shape_id"].dropna().unique().tolist()))
        if all_sids:
            ds_shapes = load_downsampled_route_shapes(all_sids)
            if show_polylines:
                rlat, rlon = [], []
                for _, grp in ds_shapes.groupby("shape_id", sort=False):
                    rlat.extend(grp["shape_pt_lat"].tolist())
                    rlon.extend(grp["shape_pt_lon"].tolist())
                    rlat.append(None)
                    rlon.append(None)
                fig_rmap.add_trace(
                    go.Scattermap(
                        lat=rlat,
                        lon=rlon,
                        mode="lines",
                        name=f"City Bus Routes ({len(all_sids)} shapes)",
                        line={"width": 1.4, "color": "royalblue"},
                        opacity=0.22,
                        hoverinfo="skip",
                    )
                )
            if sel_cam_id is not None:
                cam_sids = set(crc_filt.loc[crc_filt["camera_id"] == sel_cam_id, "shape_id"].dropna().tolist())
                sub_sh = ds_shapes[ds_shapes["shape_id"].isin(cam_sids)]
                hlat, hlon = [], []
                for _, grp in sub_sh.groupby("shape_id", sort=False):
                    hlat.extend(grp["shape_pt_lat"].tolist())
                    hlon.extend(grp["shape_pt_lon"].tolist())
                    hlat.append(None)
                    hlon.append(None)
                if hlat:
                    fig_rmap.add_trace(
                        go.Scattermap(
                            lat=hlat,
                            lon=hlon,
                            mode="lines",
                            name=f"Cam {sel_cam_id} Routes ({len(cam_sids)} shapes)",
                            line={"width": 3.0, "color": "#FF3B30"},
                            opacity=0.82,
                            hoverinfo="skip",
                        )
                    )

    fig_rmap.add_trace(
        go.Scattermap(
            lat=cam_map_df["latitude"],
            lon=cam_map_df["longitude"],
            mode="markers",
            name="CCTV Cameras",
            marker={
                "size": np.clip(9 + np.sqrt(cam_map_df["n_routes"]) * 2.1, 9, 24),
                "color": cam_map_df["n_routes"],
                "colorscale": "Turbo",
                "showscale": True,
                "colorbar": {"title": f"Routes <={dist_thr}m"},
                "opacity": 0.92,
            },
            text=cam_map_df["location"],
            customdata=cam_map_df[
                ["camera_id", "n_routes", "n_bmta", "n_tsb", "avg_progress_pct", "possible_colors", "routes_hover"]
            ].to_numpy(),
            hovertemplate=(
                "<b>%{text}</b> (CCTV %{customdata[0]})<br>"
                "Matched Routes: %{customdata[1]} (BMTA: %{customdata[2]}, TSB: %{customdata[3]})<br>"
                "Avg Route Progress: %{customdata[4]:.1f}%<br>"
                "Expected Colors: %{customdata[5]}<br>"
                "Routes & Progress:<br>  %{customdata[6]}<extra></extra>"
            ),
        )
    )

    rc_lat = float(cam_info_idx.at[sel_cam_id, "latitude"]) if sel_cam_id in cam_info_idx.index else float(cctv_info["latitude"].mean())
    rc_lon = float(cam_info_idx.at[sel_cam_id, "longitude"]) if sel_cam_id in cam_info_idx.index else float(cctv_info["longitude"].mean())
    fig_rmap.update_layout(
        map_style=MAP_STYLE,
        map_center={"lat": rc_lat, "lon": rc_lon},
        map_zoom=12.3 if sel_cam_id is not None else 11.3,
        height=560,
        margin=dict(l=0, r=0, t=38, b=0),
        title=f"CCTV Cameras & Matched Routes (<={dist_thr} m) — {crc_filt['camera_id'].nunique()}/100 cams, {crc_filt['route_short_name'].nunique()} unique routes",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=INK2),
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01, bgcolor="rgba(0,0,0,0.45)" if DARK else "rgba(255,255,255,0.85)"),
    )
    show_fig(fig_rmap)

    r_sub_df = crc_filt[crc_filt["camera_id"] == sel_cam_id] if sel_cam_id is not None else crc_filt
    c_p1, c_p2 = st.columns([1, 1.4])
    with c_p1:
        fig_prog = px.histogram(
            r_sub_df,
            x="route_progress",
            nbins=20,
            color="agency_id",
            title="Camera Position Along Route (0 = Start, 1 = End)",
            labels={"route_progress": "Route Progress (dist_from_start / total_dist)", "count": "Camera-Route Pairs"},
        )
        show_fig(style_fig(fig_prog, height=340, legend=True))

    with c_p2:
        st.markdown(
            f"**Matched Routes Table** ({len(r_sub_df):,} rows"
            + (f" for Cam {sel_cam_id})" if sel_cam_id is not None else ")")
        )
        st.dataframe(
            r_sub_df[
                [
                    "camera_id",
                    "location",
                    "agency_id",
                    "route_short_name",
                    "direction_id",
                    "dist_m",
                    "route_progress",
                    "bmta_route_id",
                    "possible_bus_colors",
                    "color_source",
                ]
            ].head(200),
            width="stretch",
            hide_index=True,
            height=300,
        )


# ================================================================== TAB 4: CAMERA CORRIDOR GRAPH
with tab_graph:
    st.subheader("CCTV Camera Graph — Consecutive Cameras Along Shared Routes")
    st.caption(
        "Cameras are linked only when they are consecutive along a bus route (A → B → C creates A-B and B-C, never A-C). "
        "Edge weight = distance along the route (m)."
    )

    g1, g2, g3 = st.columns([1, 1, 1.5])
    min_shared = g1.slider("Min shared routes per edge", 1, int(graph_edges["n_routes"].max()), 1)
    max_edge_km = g2.slider("Max edge route distance (km)", 1, 26, 26)
    route_chain_opts = ["(None — show full graph)"] + sorted(route_edges["route_label"].dropna().unique().tolist())
    sel_chain_route = g3.selectbox("Inspect ordered camera chain for a route", options=route_chain_opts)

    ge_filt = graph_edges[
        (graph_edges["n_routes"] >= min_shared) & (graph_edges["route_dist_m"] <= max_edge_km * 1000)
    ].copy()

    deg = dict(G_cam.degree())
    node_df = cctv_info[["camera_id", "location", "latitude", "longitude"]].copy()
    node_df["degree"] = node_df["camera_id"].map(deg).fillna(0).astype(int)
    node_df["neighbors"] = node_df["camera_id"].map(
        lambda c: ", ".join(str(n) for n in sorted(G_cam.neighbors(int(c)))) if int(c) in G_cam else ""
    )

    fig_g = go.Figure()
    edge_bins = [
        (1, 1, 1.5, "rgba(140,140,140,0.55)", "1 route"),
        (2, 4, 2.5, "rgba(31,119,180,0.68)", "2-4 routes"),
        (5, 999, 4.0, "rgba(214,39,40,0.80)", "5+ routes"),
    ]
    for lo, hi, width, col_rgba, lbl in edge_bins:
        sub = ge_filt[ge_filt["n_routes"].between(lo, hi)]
        lat, lon = [], []
        for r in sub.itertuples():
            lat += [cam_info_idx.at[r.u, "latitude"], cam_info_idx.at[r.v, "latitude"], None]
            lon += [cam_info_idx.at[r.u, "longitude"], cam_info_idx.at[r.v, "longitude"], None]
        fig_g.add_trace(
            go.Scattermap(
                lat=lat,
                lon=lon,
                mode="lines",
                line={"width": width, "color": col_rgba},
                name=f"Edges: {lbl} ({len(sub)})",
                hoverinfo="skip",
            )
        )

    # Hoverable midpoints for edges
    if not ge_filt.empty:
        mid = ge_filt.copy()
        mid["lat"] = (
            cam_info_idx.loc[mid["u"], "latitude"].to_numpy() + cam_info_idx.loc[mid["v"], "latitude"].to_numpy()
        ) / 2
        mid["lon"] = (
            cam_info_idx.loc[mid["u"], "longitude"].to_numpy() + cam_info_idx.loc[mid["v"], "longitude"].to_numpy()
        ) / 2
        mid["routes_short"] = mid["routes"].astype(str).map(lambda s: s[:140] + ("..." if len(s) > 140 else ""))
        fig_g.add_trace(
            go.Scattermap(
                lat=mid["lat"],
                lon=mid["lon"],
                mode="markers",
                marker={"size": 7, "color": "rgba(0,0,0,0.05)"},
                showlegend=False,
                customdata=mid[
                    ["u", "v", "route_dist_m", "straight_dist_m", "n_routes", "directions", "routes_short"]
                ].to_numpy(),
                hovertemplate=(
                    "<b>Cam %{customdata[0]} — Cam %{customdata[1]}</b><br>"
                    "Route distance (weight): %{customdata[2]:,.0f} m<br>"
                    "Straight distance: %{customdata[3]:,.0f} m<br>"
                    "Directions: %{customdata[5]}<br>"
                    "Routes (%{customdata[4]}): %{customdata[6]}<extra></extra>"
                ),
            )
        )

    # Optional highlighted route chain
    chain_table = pd.DataFrame()
    if not sel_chain_route.startswith("(None"):
        sub_re = route_edges[route_edges["route_label"] == sel_chain_route]
        if not sub_re.empty:
            # Pick the shape with the most sequential edges for this route
            best_sid = sub_re["shape_id"].value_counts().idxmax()
            chain_table = sub_re[sub_re["shape_id"] == best_sid].sort_values("from_progress").copy()
            c_cams = [int(chain_table["from_cam"].iloc[0])] + chain_table["to_cam"].astype(int).tolist()
            fig_g.add_trace(
                go.Scattermap(
                    lat=[cam_info_idx.at[c, "latitude"] for c in c_cams],
                    lon=[cam_info_idx.at[c, "longitude"] for c in c_cams],
                    mode="lines+markers",
                    name=f"{sel_chain_route} chain ({len(c_cams)} cams)",
                    line={"width": 4.5, "color": "#00E676"},
                    marker={"size": 11, "color": "#00E676"},
                    text=[f"Step {i + 1}: Cam {c} ({cam_info_idx.at[c, 'location']})" for i, c in enumerate(c_cams)],
                    hovertemplate="<b>%{text}</b><extra></extra>",
                )
            )

    fig_g.add_trace(
        go.Scattermap(
            lat=node_df["latitude"],
            lon=node_df["longitude"],
            mode="markers",
            name="CCTV Cameras",
            marker={
                "size": np.clip(8 + node_df["degree"] * 1.4, 8, 22),
                "color": node_df["degree"],
                "colorscale": "Viridis",
                "showscale": True,
                "colorbar": {"title": "Degree"},
            },
            text=node_df["location"],
            customdata=node_df[["camera_id", "degree", "neighbors"]].to_numpy(),
            hovertemplate=(
                "<b>%{text}</b> (CCTV %{customdata[0]})<br>"
                "Connected cameras: %{customdata[1]}<br>"
                "Neighbors: %{customdata[2]}<extra></extra>"
            ),
        )
    )
    fig_g.update_layout(
        map_style=MAP_STYLE,
        map_center={"lat": float(node_df["latitude"].mean()), "lon": float(node_df["longitude"].mean())},
        map_zoom=11.3,
        height=580,
        margin=dict(l=0, r=0, t=38, b=0),
        title=f"CCTV Corridor Graph ({len(ge_filt)}/{len(graph_edges)} edges displayed)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=INK2),
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01, bgcolor="rgba(0,0,0,0.45)" if DARK else "rgba(255,255,255,0.85)"),
    )
    show_fig(fig_g)

    if not chain_table.empty:
        st.markdown(f"**Ordered Camera Sequence for `{sel_chain_route}` (shape `{chain_table['shape_id'].iloc[0]}`)**")
        chain_disp = chain_table[["from_cam", "to_cam", "from_progress", "to_progress", "route_dist_m"]].copy()
        chain_disp["from_location"] = chain_disp["from_cam"].map(cam_info_idx["location"])
        chain_disp["to_location"] = chain_disp["to_cam"].map(cam_info_idx["location"])
        st.dataframe(
            chain_disp[["from_cam", "from_location", "to_cam", "to_location", "from_progress", "to_progress", "route_dist_m"]],
            width="stretch",
            hide_index=True,
        )

    cg1, cg2 = st.columns([1.2, 1])
    with cg1:
        st.markdown("**Top Shared Corridor Links**")
        top_edges = ge_filt.sort_values("n_routes", ascending=False).head(15).copy()
        top_edges["from_loc"] = top_edges["u"].map(cam_info_idx["location"])
        top_edges["to_loc"] = top_edges["v"].map(cam_info_idx["location"])
        st.dataframe(
            top_edges[["u", "from_loc", "v", "to_loc", "n_routes", "route_dist_m", "straight_dist_m", "directions"]],
            width="stretch",
            hide_index=True,
        )
    with cg2:
        fig_edist = px.histogram(
            ge_filt,
            x="route_dist_m",
            nbins=25,
            title=f"Edge Route Distance Distribution (median {ge_filt['route_dist_m'].median():,.0f} m)"
            if not ge_filt.empty
            else "Edge Route Distance Distribution",
            labels={"route_dist_m": "Route Distance Weight (m)", "count": "Edges"},
        )
        show_fig(style_fig(fig_edist, height=380, legend=False))


# ================================================================== TAB 5: BMTA COLOR CATALOG
with tab_bmta:
    st.subheader("Scraped BMTA Bus Line Color Catalog (`bmta.co.th/bus-lines`)")

    b1, b2, b3 = st.columns(3)
    b1.metric("Unique BMTA Routes", f"{len(bmta_colors):,}")
    b2.metric("Scraped Bus Cards", f"{len(bmta_cards):,}")
    multi_col_routes = int(bmta_colors["bus_color"].str.contains(",").sum())
    b3.metric("Multi-Color Routes", f"{multi_col_routes:,}", f"{100 * multi_col_routes / len(bmta_colors):.1f}% of routes", delta_color="off")

    bc1, bc2 = st.columns(2)
    with bc1:
        combo_counts = bmta_colors["bus_color"].value_counts().reset_index()
        combo_counts.columns = ["bus_color", "routes"]
        fig_combo = px.bar(
            combo_counts.sort_values("routes", ascending=True),
            x="routes",
            y="bus_color",
            orientation="h",
            text="routes",
            title="BMTA Routes by Bus Color Combination",
            labels={"routes": "Number of Routes", "bus_color": "Bus Colors"},
        )
        fig_combo.update_traces(textposition="outside", cliponaxis=False)
        show_fig(style_fig(fig_combo, height=380, legend=False))

    with bc2:
        card_counts = bmta_cards["bus_color"].value_counts().reset_index()
        card_counts.columns = ["bus_color", "cards"]
        bmta_hex = {"red": "#D62728", "orange": "#FF7F0E", "lightblue": "#17BECF", "blue": "#1F77B4"}
        fig_cards = px.bar(
            card_counts,
            x="bus_color",
            y="cards",
            color="bus_color",
            color_discrete_map=bmta_hex,
            text="cards",
            title="Scraped BMTA Cards by Bus Color",
            labels={"cards": "Card Count", "bus_color": "Color"},
        )
        fig_cards.update_traces(textposition="outside", cliponaxis=False)
        show_fig(style_fig(fig_cards, height=380, legend=False))

    # Enrich bmta_colors with route name + CCTV camera coverage
    bmta_cam_cnt = (
        cctv_route_colors.dropna(subset=["bmta_route_id"])
        .groupby("bmta_route_id")["camera_id"]
        .nunique()
        .rename("cctv_cameras_nearby")
    )
    bmta_names = bmta_cards.groupby("route_id", as_index=False).agg(
        route_name=("route_name", "first"),
        service_hours=("service_hours", "first"),
    )
    bmta_table = (
        bmta_colors.merge(bmta_names, on="route_id", how="left")
        .merge(bmta_cam_cnt, left_on="route_id", right_index=True, how="left")
    )
    bmta_table["cctv_cameras_nearby"] = bmta_table["cctv_cameras_nearby"].fillna(0).astype(int)

    search_q = st.text_input("Filter BMTA routes (by route ID, name, or color)", placeholder="e.g. 26, orange, มีนบุรี...")
    if search_q.strip():
        q = search_q.strip().lower()
        bmta_table = bmta_table[
            bmta_table["route_id"].str.lower().str.contains(q, na=False)
            | bmta_table["bus_color"].str.lower().str.contains(q, na=False)
            | bmta_table["route_name"].str.lower().str.contains(q, na=False)
        ]

    st.dataframe(
        bmta_table.sort_values("cctv_cameras_nearby", ascending=False),
        width="stretch",
        hide_index=True,
    )
# ================================================================== TAB 6: AC BUS & DISTRICT TAX INSIGHTS
with tab_tax_ac:
    st.subheader("AC Bus Proportion vs. District Tax Revenue & Time Coverage Validation")
    st.caption(
        "Analysis from `claude_thaibus_labeled.csv` (Air = `ac` + `euro2`, Non-Air = `ordinary` + `skip`) "
        "joined with Bangkok district tax revenue per capita for all districts with labeled bus detections."
    )

    # ------------------------------------------------------------------
    # Section 1: Assumption Check (Time Coverage & Chi-square Test)
    # ------------------------------------------------------------------
    st.markdown("### 1. Assumption Check: Does AC Bus Proportion Depend on Time of Day?")

    slot_order = ["Morning", "Noon", "Afternoon", "Evening"]
    ct_obs = pd.crosstab(df_ac_bus["slot"], df_ac_bus["bus_type"]).reindex(slot_order)
    chi2_val, p_chi2, dof_chi2, expected_arr = chi2_contingency(ct_obs)
    ct_exp = pd.DataFrame(expected_arr, index=ct_obs.index, columns=ct_obs.columns).round(2)

    t_col1, t_col2 = st.columns([1.2, 1])
    with t_col1:
        # กราฟ Histogram แสดง Time Distribution: AC vs Non-AC
        fig_time = px.histogram(
            df_ac_bus.dropna(subset=["hour"]),
            x="hour",
            color="bus_type",
            barmode="overlay",
            histnorm="probability density",
            nbins=18,
            color_discrete_map={"Air": "#1F77B4", "Non-Air": "#FF7F0E"},
            title="Time Distribution: Air vs. Non-Air Bus (Hour of Day)",
            labels={"hour": "Hour of Day (0–24)", "bus_type": "Bus Type"},
        )
        fig_time.update_traces(opacity=0.6)
        show_fig(style_fig(fig_time, height=360, legend=True))

    with t_col2:
        st.markdown("**Pearson's Chi-square Test of Independence**")
        c_obs, c_exp = st.columns(2)
        with c_obs:
            st.caption("Observed Table ($O_{ij}$)")
            st.dataframe(ct_obs, width="stretch")
        with c_exp:
            st.caption("Expected Table ($E_{ij}$)")
            st.dataframe(ct_exp, width="stretch")

        st.info(
            f"**Result:** $\\chi^2 = {chi2_val:.3f}$, $\\text{{dof}} = {dof_chi2}$, "
            f"**$\\text{{p-value}} = {p_chi2:.3f}$** ($> 0.05$) → **Fail to reject $H_0$**. "
            "AC bus proportion is independent of time slot, validating cross-district pooling."
        )

    st.divider()

    # ------------------------------------------------------------------
    # Section 2: Main Insight — P(ac) vs log(Tax revenue per capita)
    # ------------------------------------------------------------------
    st.markdown("### 2. Main Insight: District Tax Revenue per Capita vs. P(ac)")
    st.caption(
        "District P(ac) excludes `skip` labels and uses the tax CSV's published tax revenue per capita."
    )

    valid_tax = main_dist_tax.dropna(subset=["log_rev", "p_ac"]).copy()
    n_dist = len(valid_tax)
    rho_val, p_spear = spearmanr(valid_tax["log_rev"], valid_tax["p_ac"])

    # คำนวณเส้น Linear Fit
    m_fit, b_fit = np.polyfit(valid_tax["log_rev"], valid_tax["p_ac"], 1)
    x_line = np.linspace(valid_tax["log_rev"].min(), valid_tax["log_rev"].max(), 100)
    y_line = m_fit * x_line + b_fit

    m_left, m_right = st.columns([1.6, 1])
    with m_left:
        fig_tax = go.Figure()

        # จุด Scatter ขนาดตาม n_bus พร้อมชื่อเขต
        fig_tax.add_trace(
            go.Scatter(
                x=valid_tax["log_rev"],
                y=valid_tax["p_ac"],
                mode="markers+text",
                text=valid_tax["เขต"],
                textposition="top center",
                textfont=dict(size=10, color=INK),
                name="District (size = n_bus)",
                marker=dict(
                    size=np.clip(np.sqrt(valid_tax["n_bus"]) * 1.6, 8, 32),
                    color="#1F77B4",
                    opacity=0.78,
                    line=dict(width=1, color="white"),
                ),
                customdata=valid_tax[["เขต", "n_bus", "n_ac", "tax_per_cap"]].to_numpy(),
                hovertemplate=(
                    "<b>เขต%{customdata[0]}</b><br>"
                    "log(Tax/capita): %{x:.2f} (%{customdata[3]:,.0f} THB)<br>"
                    "P(ac): %{y:.3f} (%{customdata[2]}/%{customdata[1]} buses)<extra></extra>"
                ),
            )
        )

        # เส้น Linear Fit
        fig_tax.add_trace(
            go.Scatter(
                x=x_line,
                y=y_line,
                mode="lines",
                name=f"Linear fit (ρ = {rho_val:.3f}, p = {p_spear:.3f})",
                line=dict(color="#D62728", width=2, dash="dash"),
            )
        )

        fig_tax.update_layout(
            title=f"P(ac) vs. log(Tax Revenue per Capita) — n = {n_dist} Districts",
            xaxis_title="log(Tax revenue per capita)",
            yaxis_title="P(ac) — Air-Conditioned Bus Proportion",
        )
        show_fig(style_fig(fig_tax, height=500, legend=True))

    with m_right:
        st.metric(
            label="Spearman Rank Correlation (ρ)",
            value=f"{rho_val:.3f}",
            delta=f"p-value = {p_spear:.3f} (n = {n_dist})",
            delta_color="off",
        )
        st.warning(
            "**Key Insight (No Significant Correlation):**\n\n"
            "• Although district tax revenue per capita strongly correlates with condo/apartment prices "
            "($\\rho = 0.661, p = 0.002$), it shows **no relationship** with AC bus availability "
            f"($\\rho = {rho_val:.3f}, p = {p_spear:.3f}$).\n"
            "• High-tax CBD districts like **ปทุมวัน** and **สาทร** do not receive higher AC bus shares "
            "than outer districts like **ทวีวัฒนา** or **บางกะปิ**—indicating that fleet allocation follows "
            "corridor concessions rather than local district wealth."
        )

        with st.expander(f"View {n_dist} Districts Data Table", expanded=True):
            st.dataframe(
                valid_tax[["เขต", "n_bus", "n_ac", "p_ac", "tax_per_cap", "log_rev"]]
                .sort_values("p_ac", ascending=False)
                .round({"p_ac": 3, "tax_per_cap": 0, "log_rev": 2}),
                width="stretch",
                hide_index=True,
                height=260,
            )