# Methodology

## Study period and geographic domain

WWLLN observations cover Colombia from 1 January 2015 through 31 December 2025.

Stroke records were restricted to Colombia's departmental land boundaries using official geographic information from the Instituto Geográfico Agustín Codazzi (IGAC).

Records with invalid timestamps or geographic coordinates were excluded. No additional filtering based on reporting-station counts or location residuals was applied.

## Flash reconstruction

Reconstruction was performed independently for each UTC calendar day.

Geographic coordinates were projected to EPSG:9377.

Candidate stroke groups were identified using a connected-components algorithm equivalent to DBSCAN with `min_samples = 1`.

The baseline neighborhood criteria were:

- Maximum Euclidean spatial separation: 10 km.
- Maximum temporal separation: 500 ms.

Two strokes were connected only when both conditions were satisfied. Transitive connections were merged using a union-find algorithm.

## Cluster splitting

Candidate groups were processed chronologically.

The first stroke defined the temporal and spatial origin of each reconstructed flash.

A new flash was initiated when a subsequent stroke exceeded either:

- 1000 ms from the flash origin.
- 10 km Euclidean distance from the flash origin.

The triggering stroke became the origin of the new flash.

## Clustering sensitivity

Four alternative configurations were evaluated:

- 5 km / 300 ms
- 7.5 km / 400 ms
- 7.5 km / 500 ms
- 10 km / 400 ms

These were compared with the baseline configuration of 10 km / 500 ms.

## Multiplicity

Flash multiplicity was defined as the number of WWLLN-detected strokes assigned to each reconstructed flash.

The national mean was calculated as the total number of detected strokes divided by the total number of reconstructed flashes.

## Detection-efficiency sensitivity

Hourly WWLLN relative detection-efficiency estimates were assigned to reconstructed flashes.

Annual estimates were standardized using strata defined by:

- Calendar month.
- Department.
- Relative detection-efficiency interval.

Uncertainty was evaluated using 500 day-block Bayesian bootstrap replicates.

## Statistical analysis

Annual trends were evaluated using ordinary least squares, Newey-West HAC inference, the Mann-Kendall test, and Sen's slope estimator.

Monthly occurrence-multiplicity relationships were examined using linear regression with calendar-month and year fixed effects.

## Limitations

Reconstruction was performed independently for each UTC day, so flashes crossing midnight may be divided.

Relative detection efficiency does not provide the absolute probability of detecting individual subsequent strokes.

Reconstructed flashes were not independently validated against simultaneous optical or higher-sensitivity lightning observations.

## Data restrictions

Raw WWLLN observations and reconstructed stroke-level records are not distributed through this repository.

Access to those data remains subject to WWLLN licensing conditions.
