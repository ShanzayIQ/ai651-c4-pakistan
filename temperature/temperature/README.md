# AI651 C4: Temperature and Heatwave Analysis

**Contributor:** Namra Nadeem  
**Package status:** Completed temperature data preparation and executed baseline/heatwave analysis; temperature correction training remains separate.

## Included notebooks and code

| File | Purpose |
|---|---|
| `notebooks/AIFS_Pakistan_Temperature_Full_Period_Clean.ipynb` | Preparation notebook with May pilot and completed full-period retrieval/matching outputs |
| `notebooks/AI651_C4_Temperature_Analysis.ipynb` | Executed full-period analysis notebook with all saved tables and plots |
| `scripts/temperature_full_period.py` | Standalone full-period retrieval/matching functions |
| `scripts/temperature_analysis.py` | Analysis functions extracted from the executed notebook |
| `requirements.txt` | Dependencies for both workflows, not fully version-pinned |

Markdown in the notebooks uses headings and explanations. The packaged analysis notebook preserves the uploaded code cells, saved outputs and execution counts exactly. Preparation and analysis notebooks use the Colab/Drive paths documented below; saved outputs are visible without rerunning. The scripts define functions and do not automatically execute a pipeline on import.

## Included results

The full original `temperature_analysis_outputs.zip` supplied by the user is incorporated under `results/`, rather than preview-only tables.

| Path | Contents |
|---|---|
| `results/temperature_analysis_progress.pdf` | Generated results-based report |
| `results/figures/` | Seven original exported PNG figures |
| `results/tables/` | Fourteen original CSV exports: full scorecards, per-case errors, sampling gaps, event catalogue, event-window scores, bootstrap intervals and split manifests |
| `results/derived/historical_amj_climatology_p95.nc` | Historical climatology, p95 and sample counts |
| `results/derived/test_error_maps.nc` | Held-out test bias/RMSE maps |
| `results/training_handoff.json` | Target definition, default splits and training cautions |
| `results/execution_log.txt` | Text outputs recovered from the executed analysis notebook |
| `artifact_manifest.json` | Checksums, source archive identity and verified table row counts |

No displayed-table previews substitute for full outputs in this package. The seven figure files, all CSVs, two derived NetCDFs, handoff JSON and PDF are copied byte-for-byte from the supplied analysis archive.

The large raw GRIB files, 327 MB combined source temperature dataset, daily ERA5 source cache, country mask and individual retrieval files remain in Drive. They are not included in this GitHub package. The small derived NetCDFs are included and explicitly allowed by `.gitignore`.

## Data and method

The combined source dataset has **611 complete initializations**, 28 February 2025–31 October 2026, ten lead days, and a 61 × 73 regional grid at 0.25 degrees (23–38 N, 60–78 E). Country verification uses the saved 1,299-cell Pakistan mask and cosine-latitude weights.

Primary Tmax is the maximum over **00, 06, 12 and 18 UTC**. Lead day 1 is the initialization date: `valid_date = init_time + (lead_day - 1) days`. ERA5 hourly Tmax is retained separately for the sampling diagnostic.

Target-date splits are training March 2025–January 2026, validation February 2026 and test March–September 2026. Multi-lead windows can cross split boundaries, requiring exclusion or target-specific masking in model training. Persistence repeats the preceding completed day's sampled ERA5 Tmax and is a retrospective baseline.

Historical climatology and p95 use April–June 1991–2020, with a centered 15-day calendar window clipped at the season boundaries. Heatwave verification evaluates three consecutive hot days within each forecast, with separate p95 and 45 C definitions. Overlapping forecast windows are not independent events, and observed grid-cell spells are not independent national heatwaves.

## Key results

Test-period sampled Tmax, 214 common cases per lead:

| Lead day | AIFS RMSE (C) | IFS control RMSE (C) | Persistence RMSE (C) |
|---|---:|---:|---:|
| 1 | 1.712 | 2.351 | 2.071 |
| 5 | 1.884 | 2.400 | 3.566 |
| 10 | 2.519 | 3.231 | 3.951 |

AIFS has lower test RMSE than IFS across all ten leads. Paired 14-day moving-block bootstrap intervals (1,000 replicates) for AIFS-minus-IFS RMSE are below zero at all ten leads, under the chosen resampling setup. AIFS retains a cold bias.

For AMJ 2026 at lead 10, RMSE is 2.407 C for AIFS, 3.231 C for IFS and 3.094 C for climatology. Mean ERA5 hourly-minus-four-sample Tmax is 0.677 C in AMJ; this is not a fixed forecast correction.

The observed catalogue contains 5,272 grid-cell spells across both years and both threshold definitions. For test-period p95 windows at leads 1–3, CSI is 0.112 for AIFS and 0.063 for IFS. Both models show substantial false alarms; lower temperature RMSE does not establish strong extreme-event skill.

## External source data

The default Drive folder is:

`My Drive/AI651_C4/temperature/data/processed/full_period_offset0/`

Required source files include `temperature_aligned_complete_cases.nc`, `era5_daily_reference.nc`, the country mask at `data/processed/pakistan_mask.nc`, and historical ERA5 at `data/raw/era5_t2m_1991_2020_AMJ.grib`. Paths in the notebook reflect this Colab layout. Source NetCDF/GRIB files are not embedded in the notebook or included in this package.

## Completed and remaining work

Executed stages include full-period raw forecast scores, persistence, sampling gaps, historical climatology/p95, climatology comparisons, heatwave diagnostics, uncertainty intervals, spatial maps, split manifests and report/backup generation. Temperature U-Net/GNN predictions were not supplied, so corrected-forecast evaluation was skipped. No temperature correction training results are claimed.

Remaining work includes temperature correction-model training/evaluation, agreed physical-subregion masks, optional threshold/block-length sensitivity checks, and integration with the group's rainfall work. ERA5 is a reanalysis reference rather than station truth; six-hourly maxima and forecast-system changes remain limitations.

## References and LLM usage

- [ECMWF Open Data](https://www.ecmwf.int/en/forecasts/datasets/open-data)
- [ERA5 single-level data](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels)
- [Xarray quantiles](https://docs.xarray.dev/en/stable/generated/xarray.DataArray.quantile.html)

An LLM assisted with implementation, debugging and documentation. Numerical results come from the uploaded executed notebook. The project team remains responsible for validating definitions, analysis and interpretation.
