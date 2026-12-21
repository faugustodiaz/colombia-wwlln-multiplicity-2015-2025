#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq

YEARS = range(2015, 2026)
BASELINE = "s10_t500"
ALTERNATIVES = ["s5_t300", "s7.5_t400", "s7.5_t500", "s10_t400"]
OUTPUT = Path("high_multiplicity_stability_2015_2025.parquet")
SUMMARY = Path("high_multiplicity_stability_summary.csv")


def daily_file(folder: Path, prefix: str, date_text: str) -> Path:
    return folder / f"{prefix}_{date_text}.parquet"


def analyze_day(year: int, date_text: str, configuration: str) -> pd.DataFrame:
    baseline_file = daily_file(
        Path(f"{year}_strokes_{BASELINE}"), "strokes", date_text
    )
    alternative_file = daily_file(
        Path(f"{year}_strokes_{configuration}"), "strokes", date_text
    )

    baseline = pq.read_table(
        baseline_file,
        columns=["global_stroke_id", "global_flash_id", "multiplicity"],
    ).to_pandas()
    baseline = baseline.loc[baseline["multiplicity"] > 10].copy()

    if baseline.empty:
        return pd.DataFrame()

    baseline = baseline.rename(
        columns={
            "global_flash_id": "baseline_flash_id",
            "multiplicity": "baseline_multiplicity",
        }
    )

    alternative = pq.read_table(
        alternative_file,
        columns=["global_stroke_id", "global_flash_id", "multiplicity"],
    ).to_pandas()
    alternative = alternative.rename(
        columns={
            "global_flash_id": "alternative_flash_id",
            "multiplicity": "alternative_multiplicity",
        }
    )

    linked = baseline.merge(
        alternative,
        on="global_stroke_id",
        how="left",
        validate="one_to_one",
    )

    if linked["alternative_flash_id"].isna().any():
        missing = int(linked["alternative_flash_id"].isna().sum())
        raise RuntimeError(
            f"{year}-{date_text} {configuration}: {missing} baseline strokes "
            "were not found in the alternative reconstruction."
        )

    overlaps = (
        linked.groupby(
            ["baseline_flash_id", "alternative_flash_id"],
            sort=False,
            observed=True,
        )
        .agg(
            overlap_strokes=("global_stroke_id", "size"),
            baseline_multiplicity=("baseline_multiplicity", "first"),
            alternative_multiplicity=("alternative_multiplicity", "first"),
        )
        .reset_index()
    )

    overlaps = overlaps.sort_values(
        ["baseline_flash_id", "overlap_strokes", "alternative_flash_id"],
        ascending=[True, False, True],
        kind="mergesort",
    )

    largest = overlaps.drop_duplicates(
        subset=["baseline_flash_id"], keep="first"
    ).copy()

    fragment_counts = (
        overlaps.groupby("baseline_flash_id", sort=False)
        .size()
        .rename("fragment_count")
    )
    total_external = (
        overlaps.assign(
            external_strokes=lambda x: (
                x["alternative_multiplicity"] - x["overlap_strokes"]
            )
        )
        .groupby("baseline_flash_id", sort=False)["external_strokes"]
        .sum()
        .rename("external_strokes_across_fragments")
    )

    largest = largest.join(fragment_counts, on="baseline_flash_id")
    largest = largest.join(total_external, on="baseline_flash_id")
    largest["retention_ratio"] = (
        largest["overlap_strokes"] / largest["baseline_multiplicity"]
    )
    largest["retained_M_gt_10"] = largest["overlap_strokes"] > 10
    largest["remained_intact"] = (
        (largest["overlap_strokes"] == largest["baseline_multiplicity"])
        & (largest["fragment_count"] == 1)
        & (largest["alternative_multiplicity"] == largest["baseline_multiplicity"])
    )
    largest["classification"] = pd.cut(
        largest["retention_ratio"],
        bins=[-1.0, 0.5, 0.8, 1.0000001],
        labels=["unstable", "partially stable", "stable"],
        right=False,
    ).astype("string")
    largest["year"] = year
    largest["date"] = date_text
    largest["configuration"] = configuration

    return largest[
        [
            "year", "date", "configuration", "baseline_flash_id",
            "baseline_multiplicity", "alternative_flash_id",
            "alternative_multiplicity", "overlap_strokes", "fragment_count",
            "retention_ratio", "retained_M_gt_10", "remained_intact",
            "external_strokes_across_fragments", "classification",
        ]
    ]


def main() -> None:
    parts = []

    for configuration in ALTERNATIVES:
        print(f"Starting {configuration}", flush=True)
        for year in YEARS:
            baseline_folder = Path(f"{year}_strokes_{BASELINE}")
            alternative_folder = Path(f"{year}_strokes_{configuration}")
            if not baseline_folder.is_dir() or not alternative_folder.is_dir():
                raise FileNotFoundError(
                    f"Missing folder for {year}, configuration {configuration}."
                )

            baseline_files = sorted(baseline_folder.glob("strokes_*.parquet"))
            for index, baseline_file in enumerate(baseline_files, start=1):
                date_text = baseline_file.stem.removeprefix("strokes_")
                alternative_file = daily_file(
                    alternative_folder, "strokes", date_text
                )
                if not alternative_file.exists():
                    raise FileNotFoundError(alternative_file)

                result = analyze_day(year, date_text, configuration)
                if not result.empty:
                    parts.append(result)

                if index % 50 == 0 or index == len(baseline_files):
                    print(
                        f"  {configuration} {year}: {index}/{len(baseline_files)} days",
                        flush=True,
                    )

    results = pd.concat(parts, ignore_index=True)
    results.to_parquet(OUTPUT, index=False, compression="zstd")

    summary = (
        results.groupby("configuration", sort=False, observed=True)
        .agg(
            baseline_flashes=("baseline_flash_id", "size"),
            median_retention=("retention_ratio", "median"),
            mean_retention=("retention_ratio", "mean"),
            stable=("classification", lambda x: (x == "stable").sum()),
            partially_stable=(
                "classification", lambda x: (x == "partially stable").sum()
            ),
            unstable=("classification", lambda x: (x == "unstable").sum()),
            intact=("remained_intact", "sum"),
            retained_M_gt_10=("retained_M_gt_10", "sum"),
            fragmented=("fragment_count", lambda x: (x > 1).sum()),
            with_external_strokes=(
                "external_strokes_across_fragments", lambda x: (x > 0).sum()
            ),
        )
        .reset_index()
    )

    for column in [
        "stable", "partially_stable", "unstable", "intact",
        "retained_M_gt_10", "fragmented", "with_external_strokes",
    ]:
        summary[f"{column}_percent"] = (
            100.0 * summary[column] / summary["baseline_flashes"]
        )

    summary.to_csv(SUMMARY, index=False)
    print(f"Saved: {OUTPUT}")
    print(f"Saved: {SUMMARY}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
