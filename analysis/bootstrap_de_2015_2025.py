#!/usr/bin/env python3
"""Eleven-year day-block Bayesian bootstrap of DE/month/region-standardized multiplicity.

Run from the Lightning Data project root. Reads only four Parquet columns.
Resamples day weights within each year-month; common-stratum pooled weights
are held fixed. This measures day-level sampling uncertainty, not uncertainty
in the DE maps or missed-stroke correction.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

YEARS = tuple(range(2015, 2026))
EDGES = np.array([0.0, .80, .90, .95, .99, 1.000001])


def get_daily(path):
    groups = []
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=200000, columns=["start_time", "DeNombre", "multiplicity", "relative_de"]):
        frame = batch.to_pandas()
        t = pd.to_datetime(frame["start_time"], utc=True)
        de = frame["relative_de"].to_numpy()
        m = frame["multiplicity"].to_numpy()
        region = frame["DeNombre"].fillna("UNKNOWN").astype(str)
        valid = np.isfinite(de) & (de >= 0) & (de <= 1)
        if not valid.all():
            raise ValueError(f"Invalid DE values in {path}")
        tmp = pd.DataFrame({
            "date": t.dt.strftime("%Y-%m-%d").to_numpy(),
            "month": t.dt.month.to_numpy(),
            "region": region.to_numpy(),
            "de_bin": np.searchsorted(EDGES, de, side="right") - 1,
            "n": np.ones(len(frame), dtype=np.int32),
            "m_sum": m.astype(np.float64),
            "single": (m == 1).astype(np.int32),
        })
        groups.append(tmp.groupby(["date", "month", "region", "de_bin"], sort=False, observed=True)[["n", "m_sum", "single"]].sum().reset_index())
    result = pd.concat(groups, ignore_index=True)
    return result.groupby(["date", "month", "region", "de_bin"], sort=False, observed=True)[["n", "m_sum", "single"]].sum().reset_index()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--replicates", type=int, default=500)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.replicates < 100:
        raise ValueError("Use at least 100 replicates")
    root = args.root.expanduser().resolve()
    by_year = {}
    for year in YEARS:
        path = root / "parquet" / f"{year}_flashes_s10_t500_with_de.parquet"
        print(f"Reading {year}: {path.name}", flush=True)
        by_year[year] = get_daily(path)
        print(f"  {len(by_year[year]):,} daily-stratum aggregates", flush=True)

    keys = ["month", "region", "de_bin"]
    annual = {}
    for year, df in by_year.items():
        annual[year] = df.groupby(keys, observed=True)[["n", "m_sum", "single"]].sum()
    common = annual[YEARS[0]].index
    for year in YEARS[1:]:
        common = common.intersection(annual[year].index)
    common = common.sort_values()
    if len(common) == 0:
        raise RuntimeError("No common strata")
    pooled = sum(annual[y].reindex(common)["n"] for y in YEARS)
    if len(common) < 10:
        raise RuntimeError("Too few common strata across all 11 years")
    for year in YEARS:
        retained = annual[year].reindex(common)["n"].sum()
        total = annual[year]["n"].sum()
        print(f"  {year}: common-stratum coverage {retained:,}/{total:,} ({100*retained/total:.2f}%)", flush=True)
    weights = pooled.to_numpy(dtype=float)
    weights /= weights.sum()
    print(f"Common strata: {len(common)}; pooled flash count: {int(pooled.sum()):,}", flush=True)

    arrays = {}
    for year in YEARS:
        df = by_year[year]
        days = sorted(df["date"].unique())
        day_index = pd.Index(days)
        dates = pd.to_datetime(day_index)
        day_month = dates.month.to_numpy()
        n = np.zeros((len(days), len(common)), dtype=np.float64)
        s = np.zeros_like(n)
        ones = np.zeros_like(n)
        stratum = pd.MultiIndex.from_frame(df[keys])
        col = common.get_indexer(stratum)
        keep = col >= 0
        row = day_index.get_indexer(df.loc[keep, "date"])
        col = col[keep]
        np.add.at(n, (row, col), df.loc[keep, "n"].to_numpy())
        np.add.at(s, (row, col), df.loc[keep, "m_sum"].to_numpy())
        np.add.at(ones, (row, col), df.loc[keep, "single"].to_numpy())
        arrays[year] = (n, s, ones, day_month)

    def standardize(n, s, ones):
        total_n = n.sum(axis=0)
        if np.any(total_n <= 0):
            return None
        return np.array([
            np.dot(weights, s.sum(axis=0) / total_n),
            100 * np.dot(weights, ones.sum(axis=0) / total_n),
        ])

    point = {y: standardize(*arrays[y][:3]) for y in YEARS}
    for y in YEARS:
        if point[y] is None:
            raise RuntimeError(f"Empty common stratum in {y}")
    print("Point estimates (multiplicity, single-stroke %):", point, flush=True)

    rng = np.random.default_rng(args.seed)
    samples = np.empty((args.replicates, len(YEARS), 2), dtype=float)
    for b in range(args.replicates):
        for j, year in enumerate(YEARS):
            n, s, ones, months = arrays[year]
            day_weights = np.empty(len(months), dtype=float)
            for month in np.unique(months):
                mask = months == month
                draw = rng.exponential(size=mask.sum())
                day_weights[mask] = draw * mask.sum() / draw.sum()
            total_n = day_weights @ n
            total_s = day_weights @ s
            total_ones = day_weights @ ones
            samples[b, j, 0] = np.dot(weights, total_s / total_n)
            samples[b, j, 1] = 100 * np.dot(weights, total_ones / total_n)
        if (b + 1) % 100 == 0:
            print(f"Bootstrap: {b+1}/{args.replicates}", flush=True)

    annual_rows = []
    for j, year in enumerate(YEARS):
        for k, metric in enumerate(("mean_multiplicity", "single_stroke_percent")):
            low, high = np.percentile(samples[:, j, k], [2.5, 97.5])
            annual_rows.append({"year": year, "metric": metric,
                                "estimate": point[year][k],
                                "ci95_lower": low, "ci95_upper": high})
    annual_result = pd.DataFrame(annual_rows)
    annual_output = root / "parquet" / "de_standardized_annual_2015_2025_ci.csv"
    annual_result.to_csv(annual_output, index=False)

    comparison_rows = []
    comparisons = [(year, year - 1) for year in range(2016, 2026)]
    comparisons += [(2019, 2018), (2019, 2020)]
    comparisons = list(dict.fromkeys(comparisons))
    for a, b in comparisons:
        ia, ib = YEARS.index(a), YEARS.index(b)
        diffs = samples[:, ia, :] - samples[:, ib, :]
        for k, metric in enumerate(("mean_multiplicity", "single_stroke_percentage_points")):
            low, high = np.percentile(diffs[:, k], [2.5, 97.5])
            comparison_rows.append({"comparison": f"{a}-{b}", "metric": metric,
                                    "difference": point[a][k] - point[b][k],
                                    "ci95_lower": low, "ci95_upper": high})
    comparisons_result = pd.DataFrame(comparison_rows)
    comparison_output = root / "parquet" / "de_standardized_year_differences_2015_2025_ci.csv"
    comparisons_result.to_csv(comparison_output, index=False)
    print("\nANNUAL RESULTS\n" + annual_result.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print("\n2019 COMPARISONS\n" + comparisons_result[comparisons_result["comparison"].isin(["2019-2018", "2019-2020"])].to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print(f"Saved: {annual_output}")
    print(f"Saved: {comparison_output}")


if __name__ == "__main__":
    main()
