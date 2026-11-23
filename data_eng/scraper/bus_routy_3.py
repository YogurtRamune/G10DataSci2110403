from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "raw_data"
ROUTES_CSV = ROOT / "data" / "bangkok_bus_routes.csv"
OUTPUT_CSV = ROOT / "data" / "bangkok_bus_route_stops.csv"

OUTPUT_COLUMNS = [
    "route_id",
    "route_short_name",
    "direction_id",
    "trip_id",
    "shape_id",
    "stop_order",
    "stop_id",
    "stop_name_th",
    "stop_name_en",
    "latitude",
    "longitude",
]


def load_data():
    routes = pd.read_csv(
        ROUTES_CSV,
        usecols=["route_id", "route_short_name"],
        dtype=str,
        encoding="utf-8-sig",
    )
    trips = pd.read_csv(
        RAW_DIR / "trips.txt",
        usecols=["route_id", "trip_id", "direction_id", "shape_id"],
        dtype=str,
        encoding="utf-8-sig",
    )
    stop_times = pd.read_csv(
        RAW_DIR / "stop_times.txt",
        usecols=["trip_id", "stop_id", "stop_sequence"],
        dtype={"trip_id": str, "stop_id": str},
        encoding="utf-8-sig",
    )
    stops = pd.read_csv(
        RAW_DIR / "stops.txt",
        usecols=["stop_id", "stop_name", "stop_lat", "stop_lon"],
        dtype={"stop_id": str, "stop_name": str},
        encoding="utf-8-sig",
    )
    return routes, trips, stop_times, stops


def split_stop_names(stops):
    names = stops["stop_name"].str.split(";", n=1, expand=True)
    return stops.assign(
        stop_name_th=names[0].str.strip(),
        stop_name_en=names[1].str.strip(),
    )


def join_route_stops(routes, trips, stop_times, stops):
    return (
        routes.merge(trips, on="route_id")
        .merge(stop_times, on="trip_id")
        .merge(split_stop_names(stops), on="stop_id")
        .rename(
            columns={
                "stop_sequence": "stop_order",
                "stop_lat": "latitude",
                "stop_lon": "longitude",
            }
        )
        .sort_values(["route_id", "direction_id", "trip_id", "stop_order"])
    )


def keep_unique_stop_patterns(route_stops):
    patterns = route_stops.groupby("trip_id")["stop_id"].agg(tuple)
    with_pattern = route_stops.assign(stop_pattern=route_stops["trip_id"].map(patterns))
    unique_trips = with_pattern.drop_duplicates(
        ["route_id", "direction_id", "stop_pattern"]
    )["trip_id"]
    return route_stops[route_stops["trip_id"].isin(unique_trips)]


def main():
    routes, trips, stop_times, stops = load_data()
    route_stops = join_route_stops(routes, trips, stop_times, stops)
    result = keep_unique_stop_patterns(route_stops)[OUTPUT_COLUMNS]
    result.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    print(
        f"Saved {len(result):,} rows for {result['route_id'].nunique()} routes "
        f"and {result['stop_id'].nunique():,} stops to {OUTPUT_CSV}"
    )


if __name__ == "__main__":
    main()
