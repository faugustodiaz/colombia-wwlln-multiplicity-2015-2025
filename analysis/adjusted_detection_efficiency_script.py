#!/usr/bin/env python3
"""Assign hourly WWLLN relative detection efficiency to the revised flash catalogue.

Expected project layout (run from Lightning Data):
  parquet/YYYY_flashes_s10_t500/flashes_YYYY-MM-DD.parquet
  These daily files are the revised 10 km Euclidean / 500 ms reconstruction.
  WWLLN_DE_maps/YYYY/DEYYYYMMDD.dat.gz

Output:
  parquet/YYYY_flashes_s10_t500_with_de.parquet
  parquet/detection_efficiency_processing_summary.csv
"""

from __future__ import annotations

import argparse
import gzip
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def parse_args():
    parser = argparse.ArgumentParser(
        description="Assign hourly 1-degree WWLLN relative DE to the revised Euclidean flash catalogue."
    )
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--start-year", type=int, default=2015)
    parser.add_argument("--end-year", type=int, default=2025)
    parser.add_argument("--configuration", default="s10_t500")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_de_map(path: Path) -> np.ndarray:
    """Load one documented 8640 x 180 hourly 1-degree DE map."""
    with gzip.open(path, "rt") as stream:
        data = np.loadtxt(stream, dtype=np.float32)
    if data.shape != (8640, 180):
        raise ValueError(f"Unexpected DE shape in {path}: {data.shape}")
    if not np.isfinite(data).all():
        raise ValueError(f"Non-finite DE values in {path}")
    return data


def assign_de(flashes: pd.DataFrame, de_map: np.ndarray) -> pd.DataFrame:
    required = {"global_flash_id", "multiplicity", "start_time", "first_lat", "first_lon"}
    missing = required - set(flashes.columns)
    if missing:
        raise ValueError("Missing flash columns: " + ", ".join(sorted(missing)))

    flashes = flashes.copy()
    timestamps = pd.to_datetime(flashes["start_time"], utc=True, errors="coerce")
    lon = pd.to_numeric(flashes["first_lon"], errors="coerce").to_numpy()
    lat = pd.to_numeric(flashes["first_lat"], errors="coerce").to_numpy()

    valid = (
        timestamps.notna().to_numpy()
        & np.isfinite(lon)
        & np.isfinite(lat)
        & (lon >= -180.0)
        & (lon < 180.0)
        & (lat >= -90.0)
        & (lat < 90.0)
    )
    if not valid.all():
        bad = int((~valid).sum())
        raise ValueError(f"Found {bad} flashes with invalid time or coordinates")

    lon_index = np.floor(lon + 180.0).astype(np.int16)
    lat_index = np.floor(lat + 90.0).astype(np.int16)
    hour = timestamps.dt.hour.to_numpy(dtype=np.int16)
    row_index = hour.astype(np.int32) * 360 + lon_index.astype(np.int32)

    relative_de = de_map[row_index, lat_index].astype(np.float32, copy=False)
    if ((relative_de < 0.0) | (relative_de > 1.0)).any():
        raise ValueError("Relative DE contains values outside [0, 1]")

    flashes["relative_de"] = relative_de
    flashes["de_hour_utc"] = hour.astype(np.int8)
    flashes["de_lon_index"] = lon_index
    flashes["de_lat_index"] = lat_index
    flashes["de_assignment_basis"] = "first_stroke"
    flashes["reconstruction_spatial_km"] = np.float32(10.0)
    flashes["reconstruction_temporal_ms"] = np.float32(500.0)
    flashes["reconstruction_distance_metric"] = "euclidean"
    return flashes


def process_year(root: Path, year: int, config: str, overwrite: bool):
    flash_dir = root / "parquet" / f"{year}_flashes_{config}"
    de_dir = root / "WWLLN_DE_maps" / str(year)
    output = root / "parquet" / f"{year}_flashes_{config}_with_de.parquet"

    if output.exists() and not overwrite:
        print(f"{year}: already complete -> {output.name}", flush=True)
        metadata = pq.ParquetFile(output).metadata
        return {
            "year": year,
            "days": 0,
            "flashes": metadata.num_rows,
            "elapsed_seconds": 0.0,
            "output": str(output),
            "status": "existing",
        }
    if not flash_dir.is_dir():
        raise FileNotFoundError(flash_dir)
    if not de_dir.is_dir():
        raise FileNotFoundError(de_dir)

    flash_files = sorted(flash_dir.glob("flashes_*.parquet"))
    if not flash_files:
        raise FileNotFoundError(f"No daily flash files in {flash_dir}")

    temporary = output.with_suffix(".parquet.tmp")
    if temporary.exists():
        temporary.unlink()

    writer = None
    total_flashes = 0
    start = time.perf_counter()

    try:
        for day_number, flash_file in enumerate(flash_files, start=1):
            date_text = flash_file.stem.removeprefix("flashes_")
            compact_date = date_text.replace("-", "")
            de_file = de_dir / f"DE{compact_date}.dat.gz"
            if not de_file.exists():
                raise FileNotFoundError(de_file)

            de_map = load_de_map(de_file)
            daily = pq.read_table(flash_file).to_pandas()
            daily = assign_de(daily, de_map)
            table = pa.Table.from_pandas(daily, preserve_index=False)

            if writer is None:
                writer = pq.ParquetWriter(
                    temporary,
                    table.schema,
                    compression="zstd",
                    use_dictionary=True,
                )
            writer.write_table(table)
            total_flashes += len(daily)

            if day_number % 30 == 0 or day_number == len(flash_files):
                elapsed = time.perf_counter() - start
                rate = day_number / elapsed if elapsed else 0.0
                remaining = (len(flash_files) - day_number) / rate if rate else 0.0
                print(
                    f"{year}: {day_number}/{len(flash_files)} days; "
                    f"{total_flashes:,} flashes; "
                    f"elapsed {elapsed/60:.1f} min; ETA {remaining/60:.1f} min",
                    flush=True,
                )

        writer.close()
        writer = None
        temporary.replace(output)
    except Exception:
        if writer is not None:
            writer.close()
        if temporary.exists():
            temporary.unlink()
        raise

    elapsed = time.perf_counter() - start
    return {
        "year": year,
        "days": len(flash_files),
        "flashes": total_flashes,
        "elapsed_seconds": elapsed,
        "output": str(output),
        "status": "processed",
    }


def main():
    args = parse_args()
    root = args.project_root.expanduser().resolve()
    if args.end_year < args.start_year:
        raise ValueError("--end-year must be greater than or equal to --start-year")

    rows = []
    overall_start = time.perf_counter()
    years = list(range(args.start_year, args.end_year + 1))

    for position, year in enumerate(years, start=1):
        print(f"\n[{position}/{len(years)}] Starting {year}", flush=True)
        row = process_year(root, year, args.configuration, args.overwrite)
        rows.append(row)

        elapsed_total = time.perf_counter() - overall_start
        processed_years = position
        mean_per_year = elapsed_total / processed_years
        remaining_years = len(years) - processed_years
        print(
            f"Overall elapsed: {elapsed_total/60:.1f} min; "
            f"estimated remaining: {mean_per_year * remaining_years / 60:.1f} min",
            flush=True,
        )

    summary = pd.DataFrame(rows)
    summary_path = root / "parquet" / "detection_efficiency_revised_catalogue_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"\nCompleted. Summary: {summary_path}", flush=True)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
