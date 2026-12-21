#!/usr/bin/env python3
"""Recalculate 2015-2025 OLS trends from revised flash catalogue and DE-standardized results.
Run from the Lightning Data project root. No source data are modified.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import linregress, t

root = Path(__file__).resolve().parent
folder = root / 'parquet'
base_path = folder / 'baseline_summary_2015_2025.csv'
standard_path = folder / 'de_standardized_annual_2015_2025_ci.csv'

for path in (base_path, standard_path):
    if not path.is_file():
        raise FileNotFoundError(f'Missing required input: {path}')

base = pd.read_csv(base_path)
base['year'] = pd.to_numeric(base['year'], errors='coerce')
base = base.loc[base['year'].between(2015, 2025)].copy()
base['year'] = base['year'].astype(int)
base = base.sort_values('year')

standard = pd.read_csv(standard_path)
standard = standard.loc[standard['metric'].eq('mean_multiplicity'), ['year', 'estimate']].copy()
standard = standard.rename(columns={'estimate': 'standardized_mean_multiplicity'})

annual = base[['year', 'flashes', 'mean_multiplicity']].merge(
    standard, on='year', how='inner', validate='one_to_one'
)
if annual['year'].tolist() != list(range(2015, 2026)):
    raise ValueError('Expected one complete observation per year, 2015-2025.')

results = []
for variable, label in (
    ('flashes', 'Reconstructed flash count'),
    ('mean_multiplicity', 'Unadjusted mean multiplicity'),
    ('standardized_mean_multiplicity', 'DE/month/region-standardized mean multiplicity'),
):
    x = annual['year'].to_numpy(dtype=float)
    y = annual[variable].to_numpy(dtype=float)
    fit = linregress(x, y)
    critical = t.ppf(0.975, len(x) - 2)
    low = fit.slope - critical * fit.stderr
    high = fit.slope + critical * fit.stderr
    results.append({
        'metric': label,
        'slope_per_year': fit.slope,
        'ci95_lower': low,
        'ci95_upper': high,
        'p_value': fit.pvalue,
        'r_squared': fit.rvalue ** 2,
        'n_years': len(x),
    })

out = pd.DataFrame(results)
annual.to_csv(folder / 'de_trend_annual_inputs_2015_2025.csv', index=False)
out.to_csv(folder / 'de_trend_results_2015_2025.csv', index=False)
print('\nANNUAL TREND RESULTS')
print(out.to_string(index=False, float_format=lambda value: f'{value:.7g}'))
print('\nSaved: parquet/de_trend_results_2015_2025.csv')
print('Saved: parquet/de_trend_annual_inputs_2015_2025.csv')
print('\nNote: OLS CIs describe between-year linear-trend uncertainty; they do not propagate DE-map uncertainty.')
