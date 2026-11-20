"""Build cleaned trip and hourly station-level datasets for Bay Wheels."""

import json
import logging
import zipfile
from pathlib import Path
import pandas as pd

from src.config import (
    EXTERNAL_DATA_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
)


START_TIME = pd.Timestamp("2026-01-01 00:00:00")
END_TIME = pd.Timestamp("2026-10-31 23:00:00")


def load_station_metadata() -> pd.DataFrame:
    """Load and deduplicate GBFS station metadata by its short name."""
    metadata_path = EXTERNAL_DATA_DIR / "station_information.json"
    with metadata_path.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    stations = pd.DataFrame(payload["data"]["stations"])
    required = {"short_name", "station_id", "lat", "lon", "capacity"}
    missing = required.difference(stations.columns)
    if missing:
        raise ValueError(f"Station metadata is missing columns: {sorted(missing)}")

    stations = (
        stations.dropna(subset=["short_name"])
        .drop_duplicates(subset=["short_name"], keep="first")
        .rename(
            columns={
                "station_id": "station_uuid",
                "short_name": "station_id",
                "lat": "station_lat",
                "lon": "station_lon",
            }
        )
        .loc[:, ["station_id", "station_lat", "station_lon", "capacity"]]
        .copy()
    )
    stations["station_id"] = stations["station_id"].astype(str).str.strip()
    stations["capacity"] = pd.to_numeric(stations["capacity"], errors="coerce").fillna(0)
    stations = stations[stations["station_id"] != ""]
    return stations


def get_trip_csv_members(archive: zipfile.ZipFile) -> list[str]:
    """Return CSV members while ignoring macOS metadata entries."""
    return [
        name
        for name in archive.namelist()
        if name.lower().endswith(".csv") and "__MACOSX" not in name
    ]


def load_raw_trips(valid_station_ids: set[str]) -> pd.DataFrame:
    """Load monthly trip archives, calculate duration, and retain valid trips."""
    frames: list[pd.DataFrame] = []
    archive_paths = sorted(
        path
        for path in RAW_DATA_DIR.glob("*.zip")
        if path.name[:6].isdigit()
        and "202601" <= path.name[:6] <= "202610"
    )
    if len(archive_paths) != 10:
        raise ValueError(
            f"Expected 10 monthly archives for 202601-202610, found {len(archive_paths)}"
        )

    for month_index, archive_path in enumerate(archive_paths, start=1):
        logging.info(
            "Loading raw trips %d/10: %s", month_index, archive_path.name
        )
        with zipfile.ZipFile(archive_path) as archive:
            csv_members = get_trip_csv_members(archive)
            if len(csv_members) != 1:
                raise ValueError(
                    f"Expected one CSV in {archive_path.name}, found {csv_members}"
                )
            with archive.open(csv_members[0]) as csv_file:
                trips = pd.read_csv(csv_file)

        required_columns = {
            "started_at",
            "ended_at",
            "start_station_id",
            "end_station_id",
            "rideable_type",
            "member_casual",
        }
        missing = required_columns.difference(trips.columns)
        if missing:
            raise ValueError(
                f"{archive_path.name} is missing columns: {sorted(missing)}"
            )

        trips["started_at"] = pd.to_datetime(
            trips["started_at"], format="mixed", errors="coerce"
        )
        trips["ended_at"] = pd.to_datetime(
            trips["ended_at"], format="mixed", errors="coerce"
        )
        trips["duration_seconds"] = (
            trips["ended_at"] - trips["started_at"]
        ).dt.total_seconds()

        valid_duration = trips["duration_seconds"].between(60, 86400)
        start_valid = trips["start_station_id"].isin(valid_station_ids)
        end_valid = trips["end_station_id"].isin(valid_station_ids)
        trips = trips[
            valid_duration & (start_valid | end_valid)
        ].copy()
        frames.append(trips)

    if not frames:
        return pd.DataFrame()

    cleaned = pd.concat(frames, ignore_index=True)
    cleaned["rideable_type"] = cleaned["rideable_type"].fillna("").astype(str)
    cleaned["member_casual"] = cleaned["member_casual"].fillna("").astype(str)
    for column in cleaned.select_dtypes(include=["object", "str"]).columns:
        cleaned[column] = cleaned[column].fillna("").astype(str)
    cleaned["duration_seconds"] = cleaned["duration_seconds"].astype("float32")
    cleaned["timestamp_start_hour"] = cleaned["started_at"].dt.floor("h")
    cleaned["timestamp_end_hour"] = cleaned["ended_at"].dt.floor("h")
    return cleaned


def aggregate_hourly_panel(
    trips: pd.DataFrame, station_metadata: pd.DataFrame
) -> pd.DataFrame:
    """Aggregate valid trips and build a complete station-hour panel."""
    station_ids = station_metadata["station_id"].unique()
    hours = pd.date_range(START_TIME, END_TIME, freq="h")
    panel_index = pd.MultiIndex.from_product(
        [station_ids, hours],
        names=["station_id", "timestamp_hour"],
    )
    panel = pd.DataFrame(index=panel_index)

    valid_starts = trips[trips["start_station_id"].isin(station_ids)]
    valid_ends = trips[trips["end_station_id"].isin(station_ids)]

    outflow_source = valid_starts.assign(
        count=1,
        ebike=valid_starts["rideable_type"].eq("electric_bike").astype("int32"),
        member=valid_starts["member_casual"].eq("member").astype("int32"),
    )
    outflow = (
        outflow_source
        .groupby(["start_station_id", "timestamp_start_hour"], observed=True)
        .agg(
            outflow=("count", "sum"),
            ebike_outflow=("ebike", "sum"),
            member_outflow=("member", "sum"),
        )
    )
    outflow.index.names = ["station_id", "timestamp_hour"]

    inflow_source = valid_ends.assign(
        count=1,
        ebike=valid_ends["rideable_type"].eq("electric_bike").astype("int32"),
    )
    inflow = (
        inflow_source
        .groupby(["end_station_id", "timestamp_end_hour"], observed=True)
        .agg(
            inflow=("count", "sum"),
            ebike_inflow=("ebike", "sum"),
        )
    )
    inflow.index.names = ["station_id", "timestamp_hour"]

    panel = panel.join(outflow, how="left")
    panel = panel.join(inflow, how="left")
    panel = panel.reset_index()
    count_columns = [
        "outflow",
        "ebike_outflow",
        "member_outflow",
        "inflow",
        "ebike_inflow",
    ]
    panel[count_columns] = panel[count_columns].fillna(0).astype("int32")

    panel = panel.merge(
        station_metadata,
        on="station_id",
        how="left",
        validate="many_to_one",
    )
    panel["net_flow"] = panel["inflow"] - panel["outflow"]
    panel["imbalance_ratio"] = (
        panel["net_flow"] / panel["capacity"].replace(0, pd.NA)
    ).astype("float32")
    panel["imbalance_ratio"] = panel["imbalance_ratio"].fillna(0).astype("float32")
    return panel


def map_weather_region(metadata: pd.DataFrame) -> pd.DataFrame:
    """Map every station to a San Francisco, San Jose, or Berkeley region."""
    station_prefix = metadata["station_id"].str[:3]
    metadata["weather_region"] = "Berkeley"
    metadata.loc[
        station_prefix.str.startswith(("SJ-", "SJ")),
        "weather_region",
    ] = "San Jose"
    metadata.loc[
        station_prefix.str.startswith("SF"),
        "weather_region",
    ] = "San Francisco"

    station_prefix_full = metadata["station_id"].astype(str)
    metadata.loc[
        station_prefix_full.str.startswith("SF-"),
        "weather_region",
    ] = "San Francisco"
    metadata.loc[
        station_prefix_full.str.startswith("SJ-"),
        "weather_region",
    ] = "San Jose"
    metadata.loc[
        station_prefix_full.str.startswith(("BK-", "OK-", "EM-")),
        "weather_region",
    ] = "Berkeley"

    metadata.loc[
        (metadata["station_lat"] < 37.55)
        & (~station_prefix_full.str.startswith(("SF-", "SJ-", "BK-", "OK-", "EM-"))),
        "weather_region",
    ] = "San Jose"
    return metadata


def add_external_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Merge hourly weather and add calendar features."""
    weather_path = EXTERNAL_DATA_DIR / "weather_hourly_2026.csv"
    weather = pd.read_csv(weather_path)
    weather = weather.rename(columns={"location": "weather_region", "datetime": "timestamp_hour"})
    weather["timestamp_hour"] = pd.to_datetime(
        weather["timestamp_hour"], format="mixed", errors="coerce"
    )
    weather["timestamp_hour"] = weather["timestamp_hour"].dt.floor("h")

    panel = panel.merge(
        weather,
        on=["weather_region", "timestamp_hour"],
        how="left",
        validate="many_to_one",
    )

    panel["hour"] = panel["timestamp_hour"].dt.hour.astype("int32")
    panel["day_of_week"] = panel["timestamp_hour"].dt.day_of_week.astype("int32")
    panel["is_weekend"] = panel["day_of_week"].isin([5, 6]).astype("int8")

    spring = (
        (panel["timestamp_hour"] >= pd.Timestamp("2026-01-20"))
        & (panel["timestamp_hour"] <= pd.Timestamp("2026-05-15 23:59:59"))
    )
    fall = (
        (panel["timestamp_hour"] >= pd.Timestamp("2026-08-26"))
        & (panel["timestamp_hour"] <= pd.Timestamp("2026-12-18 23:59:59"))
    )
    panel["is_semester_active"] = (spring | fall).astype("int8")
    return panel


def add_lag_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Add only strictly historical lags and rolling means by station."""
    panel = panel.sort_values(["station_id", "timestamp_hour"]).reset_index(drop=True)
    lag_sources = ("outflow", "inflow", "net_flow")
    lag_periods = (1, 2, 3, 24, 168)

    grouped = panel.groupby("station_id", sort=False)
    for source in lag_sources:
        for lag in lag_periods:
            column = f"{source}_lag_{lag}"
            panel[column] = grouped[source].shift(lag).astype("float32")

        rolling_column = f"{source}_rolling_mean_3h"
        panel[rolling_column] = panel.groupby("station_id", sort=False)[
            source
        ].transform(
            lambda series: series.shift(1)
            .rolling(3, min_periods=1)
            .mean()
        ).astype("float32")
    return panel


def downcast_output(panel: pd.DataFrame) -> pd.DataFrame:
    """Downcast numeric columns for a compact parquet output."""
    count_columns = [
        "outflow",
        "ebike_outflow",
        "member_outflow",
        "inflow",
        "ebike_inflow",
    ]
    for column in count_columns:
        panel[column] = pd.to_numeric(panel[column], errors="coerce").fillna(0).astype("int32")

    panel["capacity"] = pd.to_numeric(panel["capacity"], errors="coerce").fillna(0).astype("int32")
    panel["net_flow"] = panel["net_flow"].fillna(0).astype("int32")
    panel["hour"] = panel["hour"].fillna(0).astype("int32")
    panel["day_of_week"] = panel["day_of_week"].fillna(0).astype("int32")
    panel["is_weekend"] = panel["is_weekend"].fillna(0).astype("int8")
    panel["is_semester_active"] = panel["is_semester_active"].fillna(0).astype("int8")

    for column in panel.select_dtypes(include=["float64"]).columns:
        panel[column] = panel[column].astype("float32")
    panel["station_lat"] = panel["station_lat"].astype("float32")
    panel["station_lon"] = panel["station_lon"].astype("float32")
    panel["imbalance_ratio"] = panel["imbalance_ratio"].astype("float32")
    return panel


def main() -> None:
    """Run the complete trip and station-hour preprocessing pipeline."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    logging.info("Loading station metadata")
    station_metadata = load_station_metadata()
    valid_station_ids = set(station_metadata["station_id"])
    station_metadata = map_weather_region(station_metadata)

    logging.info("Loading and cleaning trip archives")
    cleaned_trips = load_raw_trips(valid_station_ids)
    cleaned_trips_path = PROCESSED_DATA_DIR / "cleaned_trips.parquet"
    cleaned_trips.to_parquet(cleaned_trips_path, index=False)
    logging.info(
        "Saved %d cleaned trips to %s",
        len(cleaned_trips),
        cleaned_trips_path,
    )

    logging.info("Building hourly station panel")
    panel = aggregate_hourly_panel(cleaned_trips, station_metadata)
    panel = add_external_features(panel)
    panel = add_lag_features(panel)
    panel = downcast_output(panel)

    panel_path = PROCESSED_DATA_DIR / "hourly_station_demand.parquet"
    panel.to_parquet(panel_path, index=False)
    logging.info(
        "Saved %d hourly station rows to %s",
        len(panel),
        panel_path,
    )


if __name__ == "__main__":
    main()