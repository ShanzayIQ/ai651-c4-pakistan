# AI651 C4: Temperature Forecast Preparation and Evaluation

**Contributor:** Namra Nadeem  
**Notebook:** `AIFS_Pakistan_Temperature_Full_Period_Clean.ipynb`

## Overview

This notebook documents temperature data preparation and preliminary evaluation over Pakistan. It compares ECMWF AIFS Single and the physics-based IFS control forecast against ERA5 reanalysis, beginning with a May 2025 pilot and extending to a full-period aligned temperature dataset.

The cleaned notebook contains headings and methodological explanations. Its code, saved outputs and execution counts are preserved from the executed version.

## Completed Work

- ERA5 hourly reference coverage audited from 1 February 2025 through 9 November 2026: **zero missing required hourly timestamps**.
- Two ERA5 daily-maximum definitions saved for **647 valid dates**.
- AIFS and IFS control forecasts retrieved and cropped to the shared Pakistan grid.
- **611 complete initialization dates**, from **28 February 2025 to 31 October 2026**, matched across both models and ERA5, with lead days 1–10.
- **27 excluded starts** from 1–27 February 2025, when AIFS is unavailable through the selected open-data retrieval route. One excluded date also lacks IFS; this does not reduce the 611 complete cases.
- Combined NetCDF dataset and coverage CSV saved and verified.
- May pilot temperature scorecards, country mask, persistence comparisons and figures produced.

Full-period forecast scorecards and temperature correction-model results are not reported by this notebook.

## Data and Spatial Domain

| Component | Specification |
|---|---|
| AI forecast | ECMWF AIFS Single |
| Numerical forecast | ECMWF IFS control |
| Reference | ERA5 2 m temperature |
| Bounding box | 23–38°N, 60–78°E |
| Grid spacing | 0.25° |
| Regional grid | 61 latitude × 73 longitude points |
| Full-period coordinate order | Latitude and longitude ascending |
| Initialization time | 00 UTC |
| Requested initialization period | 1 February 2025–31 October 2026 |
| Historical temperature source | ERA5, April–June 1991–2020 |

The combined dataset retains the rectangular bounding box. Pakistan-only pilot scores apply a saved Natural Earth grid-cell-centre mask containing **1,299 cells**, with cosine-latitude weights. The boundary convention is recorded in the mask metadata.

## Temperature and Lead-Day Definitions

The full-period dataset follows the rainfall pipeline:

```text
valid_date = init_time + (lead_day - 1) days
```

- Lead day 1: forecast hours **0, 6, 12, 18**.
- Lead day 10: forecast hours **216, 222, 228, 234**.
- Daily Tmax: maximum of the **00, 06, 12 and 18 UTC** instantaneous temperatures on the valid date.

All three primary variables use the same four-sample definition. ERA5's maximum over all 24 hourly values is stored separately as `tmax_era5_hourly` in the daily reference file. A four-sample maximum can miss a peak between sample times and is not identical to the hourly daily maximum.

**The May pilot uses a different convention:** lead day 1 is the next calendar day, with forecast hours 24, 30, 36 and 42. Its results remain separate from the rain-aligned full-period dataset.

## Notebook Organization

| Sections | Content |
|---|---|
| 0–9 | Initial archive exploration, coverage, units and case studies |
| 10–12 | May ERA5 preparation and matched day-1 forecasts |
| 13–14 | Rectangular-crop and Pakistan-only evaluation |
| 15 | Instantaneous temperature at lead days 1–10 |
| 16–17 | Sampled daily maxima and lead-dependent errors |
| 18 | Persistence baseline on common pilot cases |
| 19 | Pilot extensions and output organization |
| 20–25 | Full-period settings, archive checks, ERA5 audit and forecast retrieval |
| 26–27 | Combined dataset, coverage and methodological limitations |

The initial exploratory archive URL is a legacy source. The May forecast comparison uses `dynamical_catalog`; full-period retrieval uses `ecmwf-opendata` and Google's public mirror. The IFS request changes from `enfo/cf` to `oper/fc` on **13 May 2026**, following the supplied rainfall pipeline.

## Saved Files

The default Google Drive root is:

```text
/content/drive/MyDrive/AI651_C4/temperature/
```

The full-period outputs are under `data/processed/full_period_offset0/`:

| File or directory | Contents |
|---|---|
| `aifs/` | AIFS sampled daily maxima by initialization |
| `ifs_cf/` | IFS control sampled daily maxima by initialization |
| `era5_daily_reference.nc` | Four-sample and 24-hourly-sample ERA5 maxima |
| `matched/` | One aligned forecast–ERA5 file per complete initialization |
| `temperature_aligned_complete_cases.nc` | Combined dataset containing all 611 complete starts |
| `coverage.csv` | Complete and excluded starts with reasons |
| `logs/` | Retrieval logs and ERA5 missing-hour audit |

The country mask is stored at `data/processed/pakistan_mask.nc`. May pilot files, CSV scorecards and figures remain in their original processed-data and figure folders. The notebook does not embed the external data files themselves.

### Combined NetCDF Schema

| Item | Definition |
|---|---|
| Dimensions | `init_time`, `lead_day`, `lat`, `lon` |
| Shape | 611 × 10 × 61 × 73 |
| Coordinate | `valid_date(init_time, lead_day)` |
| Variables | `tmax_aifs`, `tmax_ifs_cf`, `tmax_era5` |
| Temperature units | `degree_Celsius` |
| Lead-day convention | Initialization date is day 1 |

## Preliminary May Results

Pakistan-only instantaneous temperature at **00 UTC**, verified over **May 2–31, 2025**, using 24-hour forecasts:

| Model | MAE (°C) | RMSE (°C) | Bias (°C) |
|---|---:|---:|---:|
| AIFS | 1.329 | 2.035 | +0.078 |
| IFS control | 1.925 | 2.476 | −1.045 |

Sampled daily Tmax, using **20 common May 2–21 initializations**, at pilot lead day 10:

| Model | RMSE (°C) |
|---|---:|
| AIFS | 2.610 |
| IFS control | 3.224 |
| Persistence | 5.048 |

Persistence repeats the preceding completed day's ERA5 sampled Tmax. It is a retrospective reference baseline, not a claim of operational ERA5 availability. These limited May findings are not full-period or held-out correction-model results.

## Environment and Reproducibility

The workflow was executed in Google Colab with Google Drive storage. CPU processing supports retrieval, GRIB decoding, regional cropping and NetCDF writing. The principal dependencies are Python, NumPy, pandas, xarray, netCDF4, cfgrib, ecCodes, ecmwf-opendata, dynamical-catalog, matplotlib, geopandas, Shapely and requests. Installation cells specify the dependencies used by the corresponding notebook stages; the environment is not fully version-pinned.

Forecast retrieval writes temporary files, verifies reopened values and then assigns final filenames. Existing forecast files are validated before reuse. Saved notebook outputs are an execution record; they do not restore Python variables in a fresh runtime. Google Colab's Drive mount is specific to the Colab environment.

## Remaining Work and Limitations

Remaining analyses include full-period temperature scorecards, historical climatology and percentile thresholds, heatwave verification, uncertainty estimation, agreed regional analysis, and temperature U-Net/GNN training and held-out evaluation. The separate `AI651_C4_Temperature_Analysis.ipynb` contains the prepared analysis workflow; its numerical results depend on execution against the saved data.

Important methodological considerations are:

- ERA5 is a reanalysis reference, not direct station truth at every grid cell.
- Six-hourly sampled maxima may underestimate peaks between sample times.
- The study spans forecast-system changes that can affect interpretation.
- Historical climatology data currently cover April–June only.
- Training, validation and test assignments follow **target valid dates**, because multi-lead forecast windows can cross split boundaries.
- Input normalization and learned preprocessing must be fitted only on training data.
- The temperature correction target and validation period require agreement with the model-training workflow.

## Sources and Attribution

- [ECMWF Open Data](https://www.ecmwf.int/en/forecasts/datasets/open-data)
- [ECMWF Open Data Python Client](https://github.com/ecmwf/ecmwf-opendata)
- [Copernicus ERA5 Hourly Data on Single Levels](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels)
- [Dynamical AIFS Single Archive](https://dynamical.org/catalog/ecmwf-aifs-single-forecast/)
- [Natural Earth Country Boundaries](https://www.naturalearthdata.com/downloads/10m-cultural-vectors/10m-admin-0-countries/)

Full-period retrieval settings, the stream transition, study domain and date convention were adapted from Shanzay's supplied `03_download_forecasts.py`, `rainlib.py` and `paths.py`. Temperature retrieval uses `param="2t"` and instantaneous samples rather than precipitation accumulation and differencing. ECMWF attribution and applicable source-data licence terms remain relevant to redistributed data.

## LLM Usage Statement

An LLM assisted with code drafting, debugging, explanations and documentation. Reported results and completion counts come from saved notebook outputs. The project team is responsible for verifying the implementation, scientific definitions and conclusions. Planned analyses and training are distinguished from completed work.
