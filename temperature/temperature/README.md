# Temperature forecast verification — AI651 C4

**Author:** Namra Nadeem (25280097) · **Final revision:** 21 December 2026

This folder contains executed notebooks, final shared-mask verification tables, reproducible report figures and the temperature verification section. It is intended to sit directly at `temperature/` in the group repository (not `temperature/temperature/`).

## Files

- [Forecast acquisition and alignment notebook](notebooks/AIFS_Pakistan_Temperature_Full_Period_Clean.ipynb): original processing notebook, preserved for provenance.
- [Executed temperature analysis notebook](notebooks/AI651_C4_Temperature_Analysis.ipynb): original analyses, regression checks (Section 14), and **final shared-mask evaluation (Section 15)**.
- [Final report section](report/temperature_verification.md): methodology, key results and limitations.
- [Results](results/): seven exported CSVs from the final shared-mask run.
- [Figures](figures/): regenerated from those final CSVs, not the earlier 1,299-cell outputs.
- [Plot script](scripts/plot_final_results.py): reproduces the included figures from the results CSVs.

## Final data and evaluation

The aligned NetCDF contains 611 complete initializations, 10 lead days and a full 61 × 73 grid (0.25°; 23–38°N, 60–78°E). The earliest initialization is 28 February 2025 and latest is 31 October 2026; 27 of 638 requested starts were excluded, not imputed. Its three temperature fields are finite. Day 1 is the initialization date. Daily Tmax uses 00, 06, 12 and 18 UTC.

Final verification uses the shared `c4.masks` and `c4.metrics` implementations, cosine-latitude area weights and held-out valid dates 1 March–30 September 2026 (214 cases per lead). The five masks contain 1,306 Pakistan, 498 Indus Plains, 75 Coastal Sindh, 509 Balochistan and 224 Northern Mountains cells. The four regions are mutually exclusive and cover Pakistan. The paired moving-block bootstrap uses five-day blocks, 1,000 replicates and the shared default seed of 42.

The earlier notebook sections preserve the original 1,299-cell mask, 14-day bootstrap and corresponding figures for provenance. **Use the final Section 15 and these packaged results for the report.**

## Reproduction

You do not need to redownload forecast data to reproduce the included figures. From the repo root:

```bash
python -m pip install pandas numpy matplotlib
python temperature/scripts/plot_final_results.py
```

To rerun the final numerical evaluation, obtain the original aligned temperature dataset, the ERA5 daily-reference dataset and the AMJ historical climatology/P95 cache from the project data storage. Keep the shared elevation file in `$C4_DATA/shared/era5_static_pakistan.nc`. Use a working checkout of the team's `p3-model` branch or copy its shared `src/c4` package, including the GeoJSON, into your working checkout; no branch merge is needed. Install `c4` from the project repository, and install the numerical/geospatial dependencies:

```bash
python -m pip install -e .
python -m pip install numpy pandas xarray netCDF4 h5netcdf scipy matplotlib reportlab cfgrib eccodes regionmask "shapely>=2" geopandas
```

The first use of regionmask may download the Natural Earth country boundaries. Set the data root and correct local paths in notebook Section 15:

```text
C4_DATA/
├── shared/
│   └── era5_static_pakistan.nc
└── temperature/
    └── data/processed/full_period_offset0/
        ├── temperature_aligned_complete_cases.nc
        ├── era5_daily_reference.nc
        └── analysis/
            ├── derived/historical_amj_climatology_p95.nc
            └── tables/with_persistence_per_case.csv
```

The final notebook contains the executed Colab steps, including package and elevation setup. The saved run used `/content/gdrive/MyDrive/AI651_C4`; adapt mount paths to your environment. Run the final shared-mask cells sequentially with the required inputs. The validated data and historical cache are external, not included in Git. The notebooks' saved outputs remain intact.

## Final output inventory

| CSV | Rows | Scope |
|---|---:|---|
| regional_forecast_scores.csv | 400 | 5 masks × 10 leads × 2 models × 4 groups |
| regional_bootstrap_5day.csv | 50 | 5 masks × 10 leads, national/regional paired intervals |
| regional_baseline_scores.csv | 700 | AIFS, IFS, persistence and AMJ climatology |
| regional_sampling_gap_daily.csv | 3235 | 647 daily gaps for each mask |
| regional_sampling_gap_by_season.csv | 20 | 5 masks × 4 seasons |
| regional_sampling_gap_overall.csv | 5 | Overall regional summaries |
| regional_heatwave_3day_window_scores.csv | 480 | 5 masks × 2 definitions × 3 groups × 2 models × 8 lead windows |

Undefined event scores are retained as missing values when their denominator is zero, rather than imputed. Regional skill and uncertainty tables use the shared definitions. The heatwave P95 diagnostic uses a local historical percentile; the fixed-threshold sensitivity analysis uses ≥45°C.

The alignment NetCDF, static elevation, GRIB files, cache, and package branch are not duplicated in this submission. The temperature correction-model results are not claimed here; they are handled separately by the correction-model workstream.
