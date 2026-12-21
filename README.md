# WWLLN-Observed Lightning Multiplicity in Colombia (2015–2025)

This repository contains the Python scripts and derived summary data supporting the research manuscript:

**WWLLN-Observed Lightning Multiplicity in Colombia during 2015–2025: A National Climatology**

## Authors

- Fernando Diaz-Ortiz
- Ismael Roa-Laguado
- Alejandro Patiño-Carrillo

Universidad de Cundinamarca, Colombia.

## Study overview

The study characterizes lightning multiplicity observed by the World Wide Lightning Location Network (WWLLN) across Colombia from 2015 to 2025.

The baseline reconstruction uses:

- Spatial threshold: 10 km
- Temporal threshold: 500 ms
- Euclidean spatial distance
- Connected-components clustering equivalent to DBSCAN with min_samples = 1
- Maximum flash duration from the first stroke: 1000 ms
- Maximum distance from the first stroke: 10 km

The analysis includes clustering sensitivity, annual and seasonal variability, regional comparisons, and relative detection-efficiency sensitivity.

## Principal results

- Detected strokes: 84,391,470
- Reconstructed flashes: 54,941,762
- Overall mean multiplicity: 1.5360 strokes per flash
- Single-stroke flashes: 71.07%
- High-multiplicity flashes (M > 10): 58,172

## Repository contents

- `reconstruction/`: Flash-reconstruction algorithms.
- `analysis/`: Statistical and sensitivity-analysis scripts.
- `summaries/`: Derived aggregate statistics.
- `documentation/`: Methodological documentation.

## Data availability

Raw WWLLN observations and reconstructed stroke-level records are not included in this repository because their redistribution is subject to WWLLN access and licensing conditions.

The scripts require authorized access to the corresponding WWLLN observations.

## Reproducibility

The analysis was performed using Python and R. Python was used for flash reconstruction and statistical processing, while R was used for selected analyses and figure generation.

See `documentation/methodology.md` for the reconstruction procedure and processing details.

## Citation

Please cite the associated research article when available. Repository citation metadata are provided in `CITATION.cff`.
