# Missing-value audit — Arctic (60–90°N) OISST subsets

Grid: 120 × 1440 cells, 16349 days. Land cells: 60297 (34.9%), ocean cells: 112503.

## NaN share by variable

| variable   |   NaN, all values (%) |   NaN on land (% of land values) |   NaN on ocean (% of ocean values) |     of which open water (%) |     of which truly missing (%) |
|:-----------|----------------------:|---------------------------------:|-----------------------------------:|----------------------------:|-------------------------------:|
| sst        |                34.894 |                          100.000 |                              0.000 |                       0.000 |                          0.000 |
| anom       |                34.895 |                          100.000 |                              0.002 |                       0.000 |                          0.002 |
| err        |                34.894 |                          100.000 |                              0.000 |                       0.000 |                          0.000 |
| icec       |                49.122 |                           99.960 |                             21.875 |                      21.582 |                          0.294 |

## Time axis

| product       | first day   | last day   |   days |   missing days |   duplicate days |
|:--------------|:------------|:-----------|-------:|---------------:|-----------------:|
| sst.day.mean  | 1982-01-01  | 2026-10-05 |  16349 |              0 |                0 |
| sst.day.anom  | 1982-01-01  | 2026-10-05 |  16349 |              0 |                0 |
| sst.day.err   | 1982-01-01  | 2026-10-05 |  16349 |              0 |                0 |
| icec.day.mean | 1982-01-01  | 2026-10-05 |  16349 |              0 |                0 |

## Sea ice: days with no data

The ice product stores open water as NaN, so ocean NaN is mostly *not* missing data (`oisst.analysis.sea_ice()` converts it to 0). Truly missing are whole days with no value anywhere:

| start | end | days |
|---|---|---|
| 1987-12-06 | 1988-01-10 | 36 |
| 2011-11-27 | 2011-11-28 | 2 |
| 2020-08-30 | 2020-08-31 | 2 |
| 2020-12-17 | 2020-12-19 | 3 |
| 2024-04-22 | 2024-04-26 | 5 |

Land cells with at least one ice value (mask mismatch at coasts): 76. `sea_ice()` drops them.

## SST anomaly NaNs over ocean

32624 NaN values over ocean on 488 day(s) in 1373 cell(s).

| day | ocean cells NaN |
|---|---|
| 2025-08-24 | 635 |
| 2025-08-25 | 588 |
| 2025-08-23 | 519 |
| 2025-08-22 | 384 |
| 2025-08-26 | 354 |
| 2025-08-21 | 335 |
| 2023-08-06 | 333 |
| 2023-08-07 | 330 |
| 2023-08-05 | 314 |
| 2023-08-08 | 310 |
