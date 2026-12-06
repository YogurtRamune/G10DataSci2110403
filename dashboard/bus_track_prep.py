"""Bus-tracking data and the graph-based cross-camera tracker (from bus_track_dashboard.py).

Pure pandas / networkx (no Streamlit), so it can be tested standalone:
    python bus_track_prep.py
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if (ROOT / "data_sci").is_dir():  # inside the G10 repo: read the data-science outputs where they live
    BUS_TRACK_DIR = ROOT / "data_sci" / "bus_track"
    COLOR_EXTRA_DIR = ROOT / "data_sci" / "color_and_extra"
    RAW_DIR = ROOT / "data_sci" / "raw_data"
    RAW_BUS_DIR = RAW_DIR / "bus_data"
    SHAPES_CSV = RAW_DIR / "route_data" / "shapes.csv"  # GTFS shapes; gitignored, may be absent
else:  # standalone copy (e.g. BIDashboard): everything sits in ./data
    BUS_TRACK_DIR = COLOR_EXTRA_DIR = RAW_DIR = RAW_BUS_DIR = Path(__file__).resolve().parent / "data"
    SHAPES_CSV = RAW_DIR / "shapes.csv"
TZ = "Asia/Bangkok"

# Detector livery codes that are city buses (the rest: truck, van, coach, other).
BUS_COLORS = ["red_cream", "blue_ev", "orange", "white_blue", "pink_purple", "yellow", "green"]

# Detected livery -> route colours (scraped BMTA catalogue) it is consistent with.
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
    "red_cream": "red", "orange": "orange", "blue_ev": "blue / lightblue",
    "white_blue": "blue / lightblue", "yellow": "yellow", "green": "green",
    "pink_purple": "pink / purple",
}
EXP_TO_FAM = {
    "red": "red", "orange": "orange", "blue": "blue / lightblue", "lightblue": "blue / lightblue",
    "blue_ev": "blue / lightblue", "yellow": "yellow", "green": "green", "pink": "pink / purple",
    "pink_purple": "pink / purple",
}


# ------------------------------------------------------------------ loaders
def load_core() -> dict[str, pd.DataFrame]:
    color_extra = pd.read_csv(COLOR_EXTRA_DIR / "color_and_extra.csv", encoding="utf-8-sig")
    for col in ["latitude", "longitude", "is_bus_confidence", "color_confidence", "unix_stamp"]:
        color_extra[col] = pd.to_numeric(color_extra[col], errors="coerce")
    color_extra["ts"] = pd.to_datetime(color_extra["unix_stamp"], unit="s", utc=True).dt.tz_convert(TZ)

    ids = {"shape_id": str, "route_id": str, "direction_id": str}
    return {
        "color_extra": color_extra,
        "cctv_route_colors": pd.read_csv(BUS_TRACK_DIR / "cctv_route_with_colors.csv", dtype=ids,
                                         encoding="utf-8-sig"),
        "route_edges": pd.read_csv(BUS_TRACK_DIR / "cctv_route_edges.csv", dtype=ids, encoding="utf-8-sig"),
        "graph_edges": pd.read_csv(BUS_TRACK_DIR / "cctv_graph_edges.csv", encoding="utf-8-sig"),
        "bmta_colors": pd.read_csv(RAW_BUS_DIR / "bmta_bus_colors.csv", dtype=str, encoding="utf-8-sig"),
        "bmta_cards": pd.read_csv(RAW_BUS_DIR / "bmta_bus_cards_raw.csv", dtype=str, encoding="utf-8-sig"),
    }


def load_downsampled_route_shapes(shape_ids: tuple[str, ...], step: int = 30) -> pd.DataFrame:
    """Every `step`-th point (plus the last) of the given GTFS shapes; empty if shapes.csv is absent."""
    if not SHAPES_CSV.exists():
        return pd.DataFrame(columns=["shape_id", "shape_pt_lat", "shape_pt_lon"])
    shapes = pd.read_csv(
        SHAPES_CSV, usecols=["shape_id", "shape_pt_lat", "shape_pt_lon", "shape_pt_sequence"],
        dtype={"shape_id": str, "shape_pt_lat": float, "shape_pt_lon": float, "shape_pt_sequence": int},
        encoding="utf-8-sig")
    sub = shapes[shapes["shape_id"].isin(set(shape_ids))].sort_values(["shape_id", "shape_pt_sequence"])
    sub = sub.assign(pt_idx=sub.groupby("shape_id").cumcount(),
                     pt_len=sub.groupby("shape_id")["shape_pt_lat"].transform("size"))
    sub = sub[(sub["pt_idx"] % step == 0) | (sub["pt_idx"] == sub["pt_len"] - 1)]
    return sub[["shape_id", "shape_pt_lat", "shape_pt_lon"]].reset_index(drop=True)


# ------------------------------------------------------------------ route-colour agreement
def dedup_camera_routes(cctv_route_colors: pd.DataFrame) -> pd.DataFrame:
    """One row per camera x agency x route (the closest direction/shape)."""
    return (cctv_route_colors.sort_values(["camera_id", "agency_id", "route_short_name", "dist_m"])
            .drop_duplicates(subset=["camera_id", "agency_id", "route_short_name"], keep="first"))


def expected_families(cam_routes: pd.DataFrame) -> dict[int, set[str]]:
    """Camera -> livery families of the scheduled routes passing it."""
    return (cam_routes.assign(exp=cam_routes["possible_bus_colors"].fillna("").str.split(","))
            .explode("exp")
            .assign(fam=lambda d: d["exp"].str.strip().map(EXP_TO_FAM))
            .dropna(subset=["fam"])
            .groupby("camera_id")["fam"].apply(set).to_dict())


def bus_detections(color_extra: pd.DataFrame, cam_fams: dict[int, set[str]]) -> pd.DataFrame:
    """City-bus detections, flagged when the livery matches a route that passes the camera."""
    d = color_extra[color_extra["color"].isin(BUS_COLORS)].copy()
    d["det_fam"] = d["color"].map(DET_TO_FAM)
    d["matches_route_color"] = [f in cam_fams.get(c, set()) for f, c in zip(d["det_fam"], d["cctv_id"])]
    return d


def camera_graph(camera_ids, graph_edges: pd.DataFrame) -> nx.Graph:
    g = nx.Graph()
    g.add_nodes_from(int(c) for c in camera_ids)
    for r in graph_edges.itertuples():
        g.add_edge(int(r.u), int(r.v), weight=float(r.route_dist_m), n_routes=int(r.n_routes))
    return g


# ------------------------------------------------------------------ graph-based bus tracker
def _box_iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def build_tracker_index(route_edges: pd.DataFrame, cctv_route_colors: pd.DataFrame) -> tuple[dict, dict, dict, dict]:
    route_label_colors = (
        cctv_route_colors.assign(
            route_label=cctv_route_colors["route_short_name"] + " (" + cctv_route_colors["agency_id"] + ")")
        .drop_duplicates("route_label").set_index("route_label")["possible_bus_colors"].fillna("").to_dict())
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


def run_bus_tracker(color_extra: pd.DataFrame, route_edges: pd.DataFrame, cctv_route_colors: pd.DataFrame,
                    start_iso: str, end_iso: str, selected_colors: tuple[str, ...],
                    min_bus_conf: float, min_color_conf: float, v_min_kmh: float, v_max_kmh: float,
                    max_hops: int, require_route_color: bool, min_link_prob: float,
                    max_gap_min: int = 120) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Link detections of the same bus across cameras along shared routes.

    Returns (track_det: one row per detection with its track, bus_tracks: one row per track).
    """
    shape_label, shape_colors, shape_seq, cam_shape_idx = build_tracker_index(route_edges, cctv_route_colors)

    t_start, t_end = pd.Timestamp(start_iso, tz=TZ), pd.Timestamp(end_iso, tz=TZ)
    det_df = color_extra[
        color_extra["color"].isin(selected_colors)
        & (color_extra["is_bus_confidence"] >= min_bus_conf)
        & (color_extra["color_confidence"] >= min_color_conf)
        & color_extra["ts"].between(t_start, t_end)
    ].sort_values(["unix_stamp", "file"]).reset_index(drop=True)
    if det_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    det_df["det_id"] = np.arange(len(det_df))
    v_typical, speed_log_sigma, time_jitter_s, hop_decay = 18.0, 0.6, 90.0, 0.9
    same_cam_max_gap_s, same_cam_min_iou, new_bus_score = 11 * 60.0, 0.3, 0.3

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
                        "type": "same_cam", "shapes": tr["shapes"], "dist": 0.0, "speed": 0.0, "hops": 0,
                        "path": [d["cam"]], "routes": sorted({shape_label[s] for s in tr["shapes"]}),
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
                best_info = {"type": "route", "dist": dist, "speed": v, "hops": hops,
                             "path": cams[i_from: i_to + 1], "routes": []}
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
        dets = [{"det_id": int(r.det_id), "cam": int(r.cctv_id), "t": float(r.unix_stamp), "color": r.color,
                 "box": (float(r.x1), float(r.y1), float(r.x2), float(r.y2)), "file": r.file, "ts": r.ts}
                for r in fgrp.itertuples()]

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
                assign_rows.append({
                    "det_id": d["det_id"], "cam": d["cam"], "ts": d["ts"], "color": d["color"], "file": d["file"],
                    "track_id": tr["id"], "link_type": info["type"], "link_prob": round(post, 3),
                    "from_cam": from_cam, "gap_min": round((d["t"] - from_t) / 60, 1),
                    "route_dist_m": round(info["dist"], 0), "speed_kmh": round(info["speed"], 1),
                    "hops": info["hops"], "via_path": " -> ".join(map(str, info["path"])),
                    "routes": ", ".join(info["routes"][:8]),
                })
            else:
                cam_shapes = cam_shape_idx.get(d["cam"], {})
                shapes0 = {sid: i for sid, i in cam_shapes.items()
                           if (not require_route_color) or color_ok(sid, d["color"])}
                tr = {"id": len(tracks), "color": d["color"], "last_cam": d["cam"], "last_t": d["t"],
                      "last_box": d["box"], "shapes": shapes0}
                tracks.append(tr)
                active.append(tr)
                assign_rows.append({
                    "det_id": d["det_id"], "cam": d["cam"], "ts": d["ts"], "color": d["color"], "file": d["file"],
                    "track_id": tr["id"], "link_type": "new", "link_prob": np.nan, "from_cam": np.nan,
                    "gap_min": np.nan, "route_dist_m": np.nan, "speed_kmh": np.nan, "hops": np.nan,
                    "via_path": "", "routes": "",
                })

    track_det = pd.DataFrame(assign_rows).sort_values(["track_id", "ts"]).reset_index(drop=True)

    def _summarize(g: pd.DataFrame) -> pd.Series:
        links = g[g["link_type"] != "new"]
        route_links = links[links["link_type"] == "route"]
        return pd.Series({
            "color": g["color"].iloc[0],
            "n_detections": len(g),
            "n_cameras": g["cam"].nunique(),
            "first_seen": g["ts"].min(),
            "last_seen": g["ts"].max(),
            "duration_min": round((g["ts"].max() - g["ts"].min()).total_seconds() / 60, 1),
            "camera_path": " -> ".join(map(str, g["cam"])),
            "route_dist_m": float(links["route_dist_m"].sum()),
            "mean_link_prob": round(float(links["link_prob"].mean()), 3) if len(links) else np.nan,
            "likely_routes": route_links["routes"].iloc[-1] if len(route_links) else "",
        })

    bus_tracks = track_det.groupby("track_id").apply(_summarize, include_groups=False).reset_index()
    bus_tracks["avg_speed_kmh"] = np.where(
        bus_tracks["duration_min"] > 0,
        bus_tracks["route_dist_m"] / 1000 / (bus_tracks["duration_min"] / 60), np.nan).round(1)
    return track_det, bus_tracks


if __name__ == "__main__":
    c = load_core()
    print({k: v.shape for k, v in c.items()})
    fams = expected_families(dedup_camera_routes(c["cctv_route_colors"]))
    bd = bus_detections(c["color_extra"], fams)
    print("bus detections:", len(bd), "route-colour agreement:", round(100 * bd["matches_route_color"].mean(), 1), "%")
    td, tracks = run_bus_tracker(c["color_extra"], c["route_edges"], c["cctv_route_colors"],
                                 "2026-08-26 06:00", "2026-08-26 21:00", tuple(BUS_COLORS),
                                 0.5, 0.4, 4.0, 60.0, 8, True, 0.35)
    print("26 Aug 06-21:", len(td), "detections ->", len(tracks), "tracks,",
          int((tracks["n_cameras"] >= 2).sum()), "multi-camera")
    print("shapes.csv present:", SHAPES_CSV.exists())
