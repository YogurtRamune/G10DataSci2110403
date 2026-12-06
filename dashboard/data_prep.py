"""Load and join the bus/CCTV/tax/housing datasets at the Bangkok district (เขต) level.

Pure pandas (no Streamlit) so it can be tested standalone:
    python data_prep.py
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

# All inputs live in this repo's own data/ folder, so the app is self-contained.
DATA = Path(__file__).resolve().parent / "data"
SCI = DATA

OUTSIDE_BKK = "Outside Bangkok"
OPERATORS = {"BMTA": "BMTA (ขสมก.)", "TSB": "TSB (Thai Smile Bus)"}
CAPTURE_HOURS = range(6, 21)  # CCTV snapshots run 06:00-21:00
STOP_RADIUS_FACTOR = 1.2
STOP_RADIUS_MIN_KM = 3.0

# Spelling variants in tax.csv / liv_all_1_with_khet.csv -> population.csv thai_name
DISTRICT_ALIASES = {
    "ป้อมปราบฯ": "ป้อมปราบศัตรูพ่าย",
    "ราษฎร์บูรณะ": "ราษฏร์บูรณะ",
}

HOUSING_FILES = {
    "Condominium": "sansiri_apartment.csv",
    "Single house": "sansiri_houses.csv",
    "Townhouse": "sansiri_town_houses.csv",
    "Twin house": "sansiri_twin_houses.csv",
}

# Livery code -> display label (fare types from bus_fares.csv). City-bus liveries
# first, in the dashboard's validated colour order; the non-city-bus classes the
# detector also tagged (truck, van, coach, other) fold into one group.
LIVERY_LABELS = {
    "red_cream": "Red-cream · ordinary",
    "blue_ev": "Blue · NGV/EV",
    "orange": "Orange · Euro II A/C",
    "white_blue": "Cream-blue · A/C",
    "yellow": "Yellow · Euro II A/C",
    "pink_purple": "Pink-purple",
    "green": "Green",
}
OTHER_VEHICLES = "Other vehicles"  # truck, van, coach, other

_FNAME_TS = re.compile(r"_(\d{8})_(\d{6})\.jpg$", re.IGNORECASE)


# ---------------------------------------------------------------- helpers
def normalize_district(name) -> str | float:
    if not isinstance(name, str):
        return np.nan
    name = name.strip()
    return DISTRICT_ALIASES.get(name, name)


def _to_number(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.replace(",", "", regex=False).str.strip()
    return pd.to_numeric(s.replace({"-": "0", "": "0", "nan": np.nan}), errors="coerce")


def nearest_district(lat, lon, centroids: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised haversine nearest-centroid assignment.

    Returns (district thai_name per point, distance in km).
    """
    lat = np.radians(np.asarray(lat, dtype=float))[:, None]
    lon = np.radians(np.asarray(lon, dtype=float))[:, None]
    clat = np.radians(centroids["latitude"].to_numpy())[None, :]
    clon = np.radians(centroids["longitude"].to_numpy())[None, :]
    a = (np.sin((clat - lat) / 2) ** 2
         + np.cos(lat) * np.cos(clat) * np.sin((clon - lon) / 2) ** 2)
    d = 2 * 6371.0 * np.arcsin(np.sqrt(a))
    idx = d.argmin(axis=1)
    return centroids["thai_name"].to_numpy()[idx], d[np.arange(len(idx)), idx]


# ---------------------------------------------------------------- loaders
def load_population() -> pd.DataFrame:
    p = pd.read_csv(DATA / "population.csv")
    p["thai_name"] = p["thai_name"].map(normalize_district)
    return p.rename(columns={"district": "district_en"})


def load_tax() -> pd.DataFrame:
    t = pd.read_csv(SCI / "tax.csv")
    # Positional columns: rank, district, index score, pop 2568, 5 tax types, total, per capita
    cols = list(t.columns)
    out = pd.DataFrame({
        "thai_name": t[cols[1]].map(normalize_district),
        "tax_rank": pd.to_numeric(t[cols[0]], errors="coerce"),
        "tax_index": _to_number(t[cols[2]]),
        "tax_total": _to_number(t[cols[9]]),
        "tax_per_capita": _to_number(t[cols[10]]),
    })
    return out


def load_route_stops() -> pd.DataFrame:
    return pd.read_csv(DATA / "bangkok_bus_route_stops.csv")


def load_routes() -> pd.DataFrame:
    """Route catalogue: number, operator (BMTA / TSB) and English name."""
    r = pd.read_csv(DATA / "bangkok_bus_routes.csv")
    names = r["route_long_name"].fillna("").str.split(";", n=1)
    r["name_th"] = names.str[0].str.strip()
    r["name_en"] = names.str[1].fillna(names.str[0]).str.strip()
    r["operator"] = r["agency_id"].map(OPERATORS).fillna(r["agency_id"])
    return r[["route_id", "route_short_name", "operator", "name_en", "name_th"]]


def _gtfs_seconds(s: pd.Series) -> pd.Series:
    hms = s.astype(str).str.split(":", expand=True).astype(int)
    return hms[0] * 3600 + hms[1] * 60 + hms[2]


def load_trip_hourly() -> pd.DataFrame:
    """Scheduled departures per hour (columns 0-23) for each GTFS trip pattern.

    frequencies.txt gives headway windows; buses in hour h = overlap(window, h) / headway.
    """
    f = pd.read_csv(DATA / "frequencies.txt")
    f = f[f["headway_secs"] > 0].copy()
    start, end = _gtfs_seconds(f["start_time"]), _gtfs_seconds(f["end_time"])
    hourly = {}
    for h in range(24):
        lo, hi = h * 3600, (h + 1) * 3600
        overlap = (np.minimum(end, hi) - np.maximum(start, lo)).clip(lower=0)
        hourly[h] = overlap / f["headway_secs"]
    out = pd.DataFrame(hourly)
    out["trip_id"] = f["trip_id"].to_numpy()
    return out.groupby("trip_id").sum()


def build_stops(rs: pd.DataFrame, centroids: pd.DataFrame) -> pd.DataFrame:
    stops =(rs.groupby("stop_id")
               .agg(latitude=("latitude", "first"), longitude=("longitude", "first"),
                    stop_name_en=("stop_name_en", "first"),
                    n_routes=("route_id", "nunique"))
               .reset_index())
    stops["thai_name"], stops["dist_km"] = nearest_district(
        stops["latitude"], stops["longitude"], centroids)
    # Routes run into Nonthaburi/Samut Prakan. Without polygons, treat a stop as
    # outside Bangkok when it is farther from its nearest centroid than 1.2x that
    # centroid's distance to its own nearest neighbouring centroid (min 3 km).
    radius = np.maximum(STOP_RADIUS_FACTOR * stops["thai_name"].map(_neighbour_km(centroids)),
                        STOP_RADIUS_MIN_KM)
    stops.loc[stops["dist_km"] > radius, "thai_name"] = OUTSIDE_BKK
    # Map stop -> district back onto route/stop pairs to count distinct routes per district
    route_district = rs[["route_id", "stop_id"]].drop_duplicates().merge(
        stops[["stop_id", "thai_name"]], on="stop_id")
    return stops, route_district


def _neighbour_km(centroids: pd.DataFrame) -> pd.Series:
    """Distance from each district centroid to its nearest other centroid."""
    lat =np.radians(centroids["latitude"].to_numpy())
    lon = np.radians(centroids["longitude"].to_numpy())
    a = (np.sin((lat[:, None] - lat[None, :]) / 2) ** 2
         + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin((lon[:, None] - lon[None, :]) / 2) ** 2)
    dist = 2 * 6371.0 * np.arcsin(np.sqrt(a))
    np.fill_diagonal(dist, np.inf)
    return pd.Series(dist.min(axis=1), index=centroids["thai_name"].to_numpy())


def build_detections() -> pd.DataFrame:
    d = pd.read_csv(SCI / "liv_all_1_with_khet.csv")
    d["camera_id"] = d["file"].str.split("/").str[0].astype(int)
    ts = d["file"].str.extract(_FNAME_TS)
    d["timestamp"] = pd.to_datetime(ts[0] + ts[1], format="%Y%m%d%H%M%S", errors="coerce")
    d["hour"] = d["timestamp"].dt.hour
    d["thai_name"] = d["เขต"].map(normalize_district)
    d["livery_group"] = d["livery"].map(LIVERY_LABELS).fillna(OTHER_VEHICLES)
    return d[["camera_id", "file", "timestamp", "hour", "livery", "livery_group",
              "conf", "thai_name", "latitude", "longitude"]]


def build_cameras(detections: pd.DataFrame, centroids: pd.DataFrame) -> pd.DataFrame:
    c = pd.read_csv(DATA / "cctv_info.csv")
    mode = (detections.dropna(subset=["thai_name"])
                      .groupby("camera_id")["thai_name"]
                      .agg(lambda s: s.value_counts().index[0]))
    c["thai_name"] = c["camera_id"].map(mode)
    missing = c["thai_name"].isna()
    if missing.any():
        c.loc[missing, "thai_name"], _ = nearest_district(
            c.loc[missing, "latitude"], c.loc[missing, "longitude"], centroids)
    c["detections"] = c["camera_id"].map(detections["camera_id"].value_counts()).fillna(0).astype(int)
    c["detections_per_100_images"] = 100 * c["detections"] / c["image_count"]
    c["label"] = c["location_en"].where(
        ~c["location_en"].str.contains("connect BMAcctv", na=True), c["location"])
    return c


def build_weather(cameras: pd.DataFrame) -> pd.DataFrame:
    w = pd.read_csv(DATA / "cctv_weather.csv")
    return w.merge(cameras[["camera_id", "thai_name"]], on="camera_id", how="left")


def summarize_weather(weather: pd.DataFrame, date: str | None = None) -> pd.DataFrame:
    """One row per camera: weather over the whole week, or over one `date` (YYYY-MM-DD)."""
    w = weather if date is None else weather[weather["date"] == date]
    g = w.groupby("camera_id")
    return pd.DataFrame({
        "temp_mean": g["temperature_c"].mean(),
        "temp_max": g["temperature_c"].max(),
        "rain_mm": g["rain_mm"].sum(),
        "rain_hours": g["rain_mm"].agg(lambda s: int((s > 0).sum())),
        "wind_mean": g["wind_speed_kmh"].mean(),
        "gust_max": g["wind_gust_kmh"].max(),
    }).reset_index()


def build_camera_hours(detections: pd.DataFrame, weather: pd.DataFrame,
                       cameras: pd.DataFrame) -> pd.DataFrame:
    """Camera x capture-hour panel joining CCTV detections to that hour's weather.

    Open-Meteo rain is the total over the hour *ending* at the timestamp, so the
    17:00 row describes 16:00-17:00 and is matched to snapshots taken 16:xx.
    Snapshots per hour are not logged, so exposure is spread evenly:
    image_count / (days x capture hours). `base` is what the camera usually sees at
    that hour of day on that day type (weekday/weekend), leaving the hour itself out.
    """
    w = weather.copy()
    w["hour_start"] = pd.to_datetime(w["date"] + " " + w["time"]) - pd.Timedelta(hours=1)
    w = w[w["hour_start"].dt.hour.isin(CAPTURE_HOURS)]
    d = detections.dropna(subset=["timestamp"])
    hs = d["timestamp"].dt.floor("h")
    hs = hs.where(hs.dt.hour.isin(CAPTURE_HOURS), hs - pd.Timedelta(hours=1))  # 21:00:xx -> 20:00
    agg = (d.assign(hour_start=hs).groupby(["camera_id", "hour_start"])
             .agg(n=("conf", "size"), conf_sum=("conf", "sum")).reset_index())
    p = (w[["camera_id", "hour_start", "temperature_c", "rain_mm", "wind_speed_kmh", "wind_gust_kmh"]]
         .merge(agg, on=["camera_id", "hour_start"], how="left")
         .fillna({"n": 0, "conf_sum": 0.0}))
    n_days = p["hour_start"].dt.normalize().nunique()
    p = p.merge(cameras[["camera_id", "image_count"]], on="camera_id")
    p["snaps"] = p["image_count"] / (n_days * len(CAPTURE_HOURS))
    p["date"] = p["hour_start"].dt.strftime("%Y-%m-%d")
    p["hour"] = p["hour_start"].dt.hour
    p["weekend"] = p["hour_start"].dt.dayofweek >= 5
    grp = p.groupby(["camera_id", "hour", "weekend"])["n"]
    p["base"] = (grp.transform("sum") - p["n"]) / (grp.transform("size") - 1)
    return p.drop(columns="image_count")


def weather_effect(panel: pd.DataFrame, col: str, edges: list[float], labels: list[str],
                   min_hours: int = 30, n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Detection index by weather band: detections / usual detections x 100.

    95% interval from a bootstrap over cameras (hours of one camera are not independent).
    """
    p = panel.dropna(subset=["base"]).assign(
        band=pd.cut(panel[col], edges, labels=labels, right=False))
    rng = np.random.default_rng(seed)
    rows = []
    for band, g in p.groupby("band", observed=True):
        if len(g) < min_hours:
            continue
        per_cam = g.groupby("camera_id")[["n", "base"]].sum()
        n, b = per_cam["n"].to_numpy(), per_cam["base"].to_numpy()
        idx = rng.integers(0, len(n), size=(n_boot, len(n)))
        boot = 100 * n[idx].sum(1) / np.maximum(b[idx].sum(1), 1e-9)
        rows.append({"band": band, "hours": len(g), "detections": int(g["n"].sum()),
                     "index": 100 * n.sum() / b.sum() if b.sum() else np.nan,
                     "lo": np.percentile(boot, 2.5), "hi": np.percentile(boot, 97.5),
                     "conf": g["conf_sum"].sum() / g["n"].sum() if g["n"].sum() else np.nan})
    return pd.DataFrame(rows)


def build_camera_routes(cameras: pd.DataFrame, rs: pd.DataFrame, routes: pd.DataFrame,
                        trip_hourly: pd.DataFrame, radius_m: float = 300) -> pd.DataFrame:
    """Bus routes that could appear in each camera's view.

    A route is a candidate for a camera when one of its stops lies within
    `radius_m` of the camera. Returns one row per (camera, route, direction) with
    the nearest such stop and the scheduled buses per hour for that direction.
    """
    stops = rs.drop_duplicates("stop_id")[["stop_id", "stop_name_en", "latitude", "longitude"]]
    la1 = np.radians(cameras["latitude"].to_numpy())[:, None]
    lo1 = np.radians(cameras["longitude"].to_numpy())[:, None]
    la2 = np.radians(stops["latitude"].to_numpy())[None, :]
    lo2 = np.radians(stops["longitude"].to_numpy())[None, :]
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    dist = 2 * 6_371_000 * np.arcsin(np.sqrt(a))
    ci, si = np.nonzero(dist <= radius_m)
    near = pd.DataFrame({
        "camera_id": cameras["camera_id"].to_numpy()[ci],
        "stop_id": stops["stop_id"].to_numpy()[si],
        "stop_name_en": stops["stop_name_en"].to_numpy()[si],
        "dist_m": dist[ci, si],
    })
    pairs = near.merge(rs[["stop_id", "route_id", "direction_id", "trip_id"]].drop_duplicates(),
                       on="stop_id")
    # nearest qualifying stop per camera x trip pattern
    pairs = pairs.sort_values("dist_m").drop_duplicates(["camera_id", "trip_id"])
    hourly = trip_hourly.reindex(pairs["trip_id"]).fillna(0).to_numpy()
    pairs = pairs.reset_index(drop=True)
    for h in range(24):
        pairs[f"h{h}"] = hourly[:, h]
    pairs["buses_per_day"] = pairs[[f"h{h}" for h in CAPTURE_HOURS]].sum(axis=1)
    return pairs.merge(routes, on="route_id", how="left")


def summarize_camera_routes(cameras: pd.DataFrame, cam_routes: pd.DataFrame,
                            detections: pd.DataFrame) -> pd.DataFrame:
    """Per camera: candidate routes, scheduled buses vs city buses actually detected."""
    city = detections[detections["livery_group"] != OTHER_VEHICLES]
    g = cam_routes.groupby("camera_id")
    s = pd.DataFrame({
        "candidate_routes": g["route_id"].nunique(),
        "scheduled_per_day": g["buses_per_day"].sum(),
        "nearest_stop_m": g["dist_m"].min(),
    })
    out = cameras[["camera_id", "label", "thai_name", "image_count", "latitude", "longitude"]] \
        .merge(s, left_on="camera_id", right_index=True, how="left")
    out[["candidate_routes", "scheduled_per_day"]] = out[["candidate_routes", "scheduled_per_day"]].fillna(0)
    out["city_buses_seen"] = out["camera_id"].map(city["camera_id"].value_counts()).fillna(0).astype(int)
    out["seen_per_100_snapshots"] = 100 * out["city_buses_seen"] / out["image_count"]
    return out


def build_housing(centroids: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for ptype, fname in HOUSING_FILES.items():
        h = pd.read_csv(DATA / fname)
        h["type"] = ptype
        frames.append(h)
    h = pd.concat(frames, ignore_index=True)
    h["start_price_baht"] = pd.to_numeric(h["start_price_baht"], errors="coerce")
    h = h.dropna(subset=["start_price_baht", "latitude", "longitude"]).copy()
    nearest, dist = nearest_district(h["latitude"], h["longitude"], centroids)
    in_bkk = h["address"].fillna("").str.contains("กรุงเทพ|เขต", regex=True)
    h["thai_name"] = np.where(in_bkk, nearest, OUTSIDE_BKK)
    h["price_m"] = h["start_price_baht"] / 1e6
    return h[["project_id", "title", "type", "start_price_baht", "price_m",
              "project_area_rai", "address", "latitude", "longitude", "thai_name", "url"]]


# ---------------------------------------------------------------- main build
def build_all() -> dict[str, pd.DataFrame]:
    pop = load_population()
    centroids = pop[["thai_name", "latitude", "longitude"]]
    tax = load_tax()
    rs = load_route_stops()
    stops, route_district = build_stops(rs, centroids)
    det = build_detections()
    cams = build_cameras(det, centroids)
    weather = build_weather(cams)
    housing = build_housing(centroids)

    d = pop.merge(tax, on="thai_name", how="left")
    d["n_stops"] = d["thai_name"].map(stops["thai_name"].value_counts()).fillna(0).astype(int)
    d["n_routes"] = d["thai_name"].map(
        route_district.groupby("thai_name")["route_id"].nunique()).fillna(0).astype(int)
    d["stops_per_10k"] = 1e4 * d["n_stops"] / d["population"]
    d["n_cameras"] = d["thai_name"].map(cams["thai_name"].value_counts()).fillna(0).astype(int)
    d["detections"] = d["thai_name"].map(det["thai_name"].value_counts()).fillna(0).astype(int)
    d["detections_per_camera"] = (d["detections"] / d["n_cameras"]).where(d["n_cameras"] > 0)
    city_bus = det[det["livery_group"] != OTHER_VEHICLES]
    d["top_livery"] = d["thai_name"].map(
        city_bus.groupby("thai_name")["livery_group"].agg(lambda s: s.value_counts().index[0]))
    bkk_h = housing[housing["thai_name"] != OUTSIDE_BKK]
    d["n_projects"] = d["thai_name"].map(bkk_h["thai_name"].value_counts()).fillna(0).astype(int)
    d["median_price_m"] = d["thai_name"].map(bkk_h.groupby("thai_name")["price_m"].median())
    d["label"] = d["district_en"] + " (" + d["thai_name"] + ")"

    return {
        "districts": d, "stops": stops, "route_district": route_district,
        "detections": det, "cameras": cams, "weather": weather, "housing": housing,
        "route_stops": rs, "routes": load_routes(), "trip_hourly": load_trip_hourly(),
    }


if __name__ == "__main__":
    t = build_all()
    d = t["districts"]
    print(d[["district_en", "population", "tax_total", "n_stops", "n_routes",
             "n_cameras", "detections", "n_projects", "median_price_m"]].to_string())
    assert len(d) == 50 and d["thai_name"].is_unique
    assert d[["population", "tax_total", "tax_per_capita"]].notna().all().all(), "tax join gap"
    s = t["stops"]
    assert len(s) == 6757
    assert d["n_stops"].sum() == (s["thai_name"] != OUTSIDE_BKK).sum(), d["n_stops"].sum()
    print("stops in Bangkok:", d["n_stops"].sum(), "of", len(s))
    assert d["detections"].sum() == len(t["detections"]), (d["detections"].sum(), len(t["detections"]))
    assert d["n_cameras"].sum() == len(t["cameras"])
    th = t["trip_hourly"]
    assert t["route_stops"]["trip_id"].drop_duplicates().isin(th.index).all(), "trips missing headways"
    cr = build_camera_routes(t["cameras"], t["route_stops"], t["routes"], th, radius_m=300)
    assert cr["operator"].notna().all()
    cs = summarize_camera_routes(t["cameras"], cr, t["detections"])
    print("\ncamera candidates @300 m:", cs[["candidate_routes", "scheduled_per_day",
                                                  "seen_per_100_snapshots"]].describe().round(1).to_string())
    print("spearman(scheduled, seen):",
          round(cs["scheduled_per_day"].corr(cs["seen_per_100_snapshots"], method="spearman"), 2))
    ch = build_camera_hours(t["detections"], t["weather"], t["cameras"])
    assert len(ch) == len(t["cameras"]) * 7 * len(CAPTURE_HOURS), len(ch)
    assert ch["n"].sum() == len(t["detections"]), "detections lost joining to weather hours"
    fx = weather_effect(ch, "rain_mm", [1, np.inf], ["rain >= 1 mm"]).iloc[0]
    print(f"vehicles seen in rain >= 1 mm vs usual: {fx['index'] - 100:+.1f}% "
          f"(95% {fx['lo'] - 100:+.1f}% to {fx['hi'] - 100:+.1f}%)")
    print("\nOK", {k: len(v) for k, v in t.items()})
