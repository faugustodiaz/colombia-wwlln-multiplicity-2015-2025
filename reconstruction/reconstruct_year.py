#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import os
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
from pyproj import Transformer

PROJECTED_CRS = "EPSG:9377"
REQUIRED_COLUMNS = [
    "date", "hour", "lat", "lon", "resid_us", "nsta",
    "energy_J", "energy_error_J", "nstn_energy", "timestamp",
    "DeCodigo", "DeNombre",
]


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Memory-safe WWLLN reconstruction with Euclidean distance."
    )
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--spatial-km", type=float, default=10.0)
    parser.add_argument("--temporal-ms", type=float, default=500.0)
    parser.add_argument("--origin-km", type=float, default=10.0)
    parser.add_argument("--duration-ms", type=float, default=1000.0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def find_root(parent, index):
    root = index
    while parent[root] != root:
        root = parent[root]
    while parent[index] != index:
        next_index = parent[index]
        parent[index] = root
        index = next_index
    return root


def join_components(parent, rank, first, second):
    root_first = find_root(parent, first)
    root_second = find_root(parent, second)
    if root_first == root_second:
        return
    if rank[root_first] < rank[root_second]:
        parent[root_first] = root_second
    elif rank[root_first] > rank[root_second]:
        parent[root_second] = root_first
    else:
        parent[root_second] = root_first
        rank[root_first] += 1


def euclidean_connected_components(x, y, time_ns, spatial_eps_m, temporal_eps_ms):
    n_strokes = len(x)
    if n_strokes == 0:
        return np.empty(0, dtype=np.int32)

    parent = np.arange(n_strokes, dtype=np.int32)
    rank = np.zeros(n_strokes, dtype=np.uint8)
    temporal_eps_ns = int(round(temporal_eps_ms * 1_000_000.0))
    spatial_eps_squared = float(spatial_eps_m) ** 2
    left = 0

    for current in range(n_strokes):
        current_time = time_ns[current]
        while left < current and current_time - time_ns[left] > temporal_eps_ns:
            left += 1
        if left == current:
            continue
        dx = x[left:current] - x[current]
        dy = y[left:current] - y[current]
        neighbors = np.flatnonzero(dx * dx + dy * dy <= spatial_eps_squared) + left
        for neighbor in neighbors:
            join_components(parent, rank, current, int(neighbor))

    roots = np.empty(n_strokes, dtype=np.int32)
    for index in range(n_strokes):
        roots[index] = find_root(parent, index)
    _, labels = np.unique(roots, return_inverse=True)
    return labels.astype(np.int32, copy=False)


def split_cluster(cluster, maximum_duration_ms, maximum_origin_distance_m):
    cluster = cluster.sort_values(
        ["timestamp", "original_stroke_id"], kind="mergesort"
    ).copy()
    time_ns = cluster["timestamp"].astype("int64").to_numpy(copy=False)
    x = cluster["x"].to_numpy(dtype=np.float64, copy=False)
    y = cluster["y"].to_numpy(dtype=np.float64, copy=False)
    subflash = np.zeros(len(cluster), dtype=np.int32)
    current_subflash = 0
    origin = 0

    for index in range(1, len(cluster)):
        elapsed_ms = (time_ns[index] - time_ns[origin]) / 1_000_000.0
        distance_m = np.hypot(x[index] - x[origin], y[index] - y[origin])
        if elapsed_ms > maximum_duration_ms or distance_m > maximum_origin_distance_m:
            current_subflash += 1
            origin = index
        subflash[index] = current_subflash

    cluster["subflash"] = subflash
    return cluster


def reconstruct_day(
    daily,
    transformer,
    year,
    spatial_eps_m,
    temporal_eps_ms,
    maximum_duration_ms,
    maximum_origin_distance_m,
):
    daily = daily.copy()
    daily["timestamp"] = pd.to_datetime(daily["timestamp"], utc=True, errors="coerce")
    valid = (
        daily["timestamp"].notna()
        & daily["lat"].between(-90.0, 90.0)
        & daily["lon"].between(-180.0, 180.0)
    )
    daily = daily.loc[valid].copy()
    if daily.empty:
        return pd.DataFrame(), pd.DataFrame()

    # Stable within-day identifier, assigned before chronological sorting.
    daily["original_stroke_id"] = np.arange(len(daily), dtype=np.int32)
    daily = daily.sort_values(
        ["timestamp", "original_stroke_id"], kind="mergesort", ignore_index=True
    )
    daily["chronological_stroke_id"] = np.arange(len(daily), dtype=np.int32)
    day_label = daily["timestamp"].iloc[0].strftime("%Y%m%d")
    daily["global_stroke_id"] = (
        str(year) + "_" + day_label + "_" +
        daily["original_stroke_id"].map(lambda value: f"{value:07d}")
    )

    x, y = transformer.transform(
        daily["lon"].to_numpy(dtype=np.float64, copy=False),
        daily["lat"].to_numpy(dtype=np.float64, copy=False),
    )
    daily["x"] = x
    daily["y"] = y
    time_ns = daily["timestamp"].astype("int64").to_numpy(copy=False)
    daily["cluster"] = euclidean_connected_components(
        x=x,
        y=y,
        time_ns=time_ns,
        spatial_eps_m=spatial_eps_m,
        temporal_eps_ms=temporal_eps_ms,
    )

    parts = []
    for _, cluster in daily.groupby("cluster", sort=True, observed=True):
        parts.append(
            split_cluster(
                cluster=cluster,
                maximum_duration_ms=maximum_duration_ms,
                maximum_origin_distance_m=maximum_origin_distance_m,
            )
        )

    strokes = pd.concat(parts, ignore_index=True)
    del parts, daily
    strokes = strokes.sort_values(
        ["cluster", "subflash", "timestamp", "original_stroke_id"],
        kind="mergesort",
        ignore_index=True,
    )

    flash_keys = pd.MultiIndex.from_frame(strokes[["cluster", "subflash"]])
    local_flash_id, _ = pd.factorize(flash_keys, sort=False)
    strokes["flash_id"] = local_flash_id.astype(np.int32, copy=False)
    strokes["global_flash_id"] = (
        str(year) + "_" + day_label + "_" +
        strokes["flash_id"].map(lambda value: f"{value:07d}")
    )
    strokes["stroke_order"] = (
        strokes.groupby("flash_id", sort=False).cumcount().add(1).astype(np.int32)
    )
    strokes["multiplicity"] = (
        strokes.groupby("flash_id", sort=False)["flash_id"]
        .transform("size")
        .astype(np.int32)
    )

    grouped = strokes.groupby(
        ["flash_id", "global_flash_id"], sort=False, observed=True
    )
    flashes = grouped.agg(
        multiplicity=("flash_id", "size"),
        start_time=("timestamp", "first"),
        end_time=("timestamp", "last"),
        first_lat=("lat", "first"),
        first_lon=("lon", "first"),
        last_lat=("lat", "last"),
        last_lon=("lon", "last"),
        lat_centroid=("lat", "mean"),
        lon_centroid=("lon", "mean"),
        DeCodigo=("DeCodigo", "first"),
        DeNombre=("DeNombre", "first"),
        energy_total=("energy_J", "sum"),
        energy_max=("energy_J", "max"),
        energy_mean=("energy_J", "mean"),
    ).reset_index()
    flashes["multiplicity"] = flashes["multiplicity"].astype(np.int32)
    flashes["duration_ms"] = (
        flashes["end_time"] - flashes["start_time"]
    ).dt.total_seconds() * 1000.0

    stroke_columns = [
        "global_flash_id", "flash_id", "global_stroke_id", "original_stroke_id",
        "chronological_stroke_id", "stroke_order", "multiplicity", "timestamp",
        "date", "hour", "lat", "lon", "resid_us", "nsta", "energy_J",
        "energy_error_J", "nstn_energy", "DeCodigo", "DeNombre",
    ]
    flash_columns = [
        "global_flash_id", "flash_id", "multiplicity", "start_time", "end_time",
        "duration_ms", "first_lat", "first_lon", "last_lat", "last_lon",
        "lat_centroid", "lon_centroid", "DeCodigo", "DeNombre", "energy_total",
        "energy_max", "energy_mean",
    ]
    return strokes[stroke_columns], flashes[flash_columns]


def write_parquet_atomic(dataframe, output_file):
    temporary_file = output_file.with_suffix(output_file.suffix + ".tmp")
    if temporary_file.exists():
        temporary_file.unlink()
    dataframe.to_parquet(
        temporary_file, index=False, compression="zstd", engine="pyarrow"
    )
    temporary_file.replace(output_file)


def main():
    args = parse_arguments()
    for name, value in [
        ("--spatial-km", args.spatial_km),
        ("--temporal-ms", args.temporal_ms),
        ("--origin-km", args.origin_km),
        ("--duration-ms", args.duration_ms),
    ]:
        if value <= 0:
            raise ValueError(f"{name} must be greater than zero.")

    input_file = Path(f"{args.year}.parquet")
    configuration = f"s{args.spatial_km:g}_t{args.temporal_ms:g}"
    stroke_dir = Path(f"{args.year}_strokes_{configuration}")
    flash_dir = Path(f"{args.year}_flashes_{configuration}")

    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_file.resolve()}")

    stroke_dir.mkdir(parents=True, exist_ok=True)
    flash_dir.mkdir(parents=True, exist_ok=True)
    for directory in (stroke_dir, flash_dir):
        for temporary_file in directory.glob("*.tmp"):
            temporary_file.unlink()

    dataset = ds.dataset(str(input_file), format="parquet")
    missing_columns = set(REQUIRED_COLUMNS) - set(dataset.schema.names)
    if missing_columns:
        raise RuntimeError(
            "Missing required columns: " + ", ".join(sorted(missing_columns))
        )

    transformer = Transformer.from_crs(
        "EPSG:4326", PROJECTED_CRS, always_xy=True
    )
    first_day = datetime(args.year, 1, 1, tzinfo=timezone.utc)
    final_day = datetime(args.year + 1, 1, 1, tzinfo=timezone.utc)
    processing_days = pd.date_range(
        first_day, final_day, inclusive="left", freq="D"
    )

    for day_number, day_start in enumerate(processing_days, start=1):
        day_end = day_start + pd.Timedelta(days=1)
        date_label = day_start.strftime("%Y-%m-%d")
        stroke_file = stroke_dir / f"strokes_{date_label}.parquet"
        flash_file = flash_dir / f"flashes_{date_label}.parquet"

        if stroke_file.exists() and flash_file.exists() and not args.overwrite:
            print(
                f"[{day_number}/{len(processing_days)}] {date_label}: already complete",
                flush=True,
            )
            continue

        print(
            f"[{day_number}/{len(processing_days)}] {date_label}: processing",
            flush=True,
        )
        day_filter = (
            pc.field("timestamp") >= pa.scalar(day_start.to_pydatetime())
        ) & (
            pc.field("timestamp") < pa.scalar(day_end.to_pydatetime())
        )
        table = dataset.to_table(columns=REQUIRED_COLUMNS, filter=day_filter)
        if table.num_rows == 0:
            print("  no records", flush=True)
            continue

        daily = table.to_pandas()
        del table
        strokes, flashes = reconstruct_day(
            daily=daily,
            transformer=transformer,
            year=args.year,
            spatial_eps_m=args.spatial_km * 1000.0,
            temporal_eps_ms=args.temporal_ms,
            maximum_duration_ms=args.duration_ms,
            maximum_origin_distance_m=args.origin_km * 1000.0,
        )
        del daily

        write_parquet_atomic(strokes, stroke_file)
        write_parquet_atomic(flashes, flash_file)
        high_count = int((flashes["multiplicity"] > 10).sum())
        maximum_multiplicity = int(flashes["multiplicity"].max())
        print(
            f"  {len(strokes):,} strokes; {len(flashes):,} flashes; "
            f"{high_count:,} with M > 10; maximum M = {maximum_multiplicity}",
            flush=True,
        )
        del strokes, flashes
        gc.collect()

    print(f"\nCompleted reconstruction for {args.year}.", flush=True)
    print(f"Stroke outputs: {stroke_dir}", flush=True)
    print(f"Flash outputs: {flash_dir}", flush=True)


if __name__ == "__main__":
    main()
