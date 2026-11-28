# Rain & monsoon (P2)

Owner: P2 · branch `p2-rain` · figures and tables go in `results/rain/`.

Runs on a normal laptop CPU; no GPU needed. The slow part is downloading.

## Before you start

- `conda activate c4` and `C4_DATA` set (see the main README)
- Copernicus CDS account + `~/.cdsapirc`, and the ERA5 licence accepted on the dataset page
- NASA Earthdata account (`earthaccess` asks for the login the first time)
- ~30 GB free disk while downloading; the kept data is under 1 GB

## Pipeline (run from the repo folder)

| Step | Command | What it makes | Time |
|---|---|---|---|
| 1 | `python rain/scripts/01_download_era5.py --period recent` | ERA5 hourly rain, Feb 2025 – Nov 2026 | CDS queue: minutes–hours |
| 1 | `python rain/scripts/01_download_era5.py --period clim` | ERA5 hourly rain, 1991–2020 | CDS queue: hours, **start first** |
| 2 | `python rain/scripts/02_download_imerg.py` | IMERG daily, Final run + Late run for recent days | ~1–2 h |
| 3 | `python rain/scripts/03_download_forecasts.py --model aifs` | AIFS Single precipitation, days 1–10 | ~1–3 h |
| 3 | `python rain/scripts/03_download_forecasts.py --model ifs_cf` | IFS ENS control precipitation, days 1–10 | ~1–3 h |
| 4 | `python rain/scripts/04_forecast_24h.py --model aifs` (and `ifs_cf`) | 24 h totals in mm, Zarr | minutes |
| 5 | `python rain/scripts/05_obs_daily.py` | ERA5 and IMERG daily totals on one grid | minutes |
| 6 | `python rain/scripts/06_align.py` | `shared/rain_aligned_pakistan.zarr` — **handoff to P3** | minutes |
| 7 | `python rain/scripts/07_heavy_rain_labels.py` | p95 wet-day thresholds, heavy-rain labels, event counts | minutes |

Steps 1, 2 and 3 are independent; run them in separate terminals at the same time.
Every download script skips files it already has, so just re-run it after a failure.
Step 3 lists dates it could not get in `failed_dates.txt`.

Check the helpers on fake data any time: `pytest rain/tests`

## Conventions used here

- `tp24` = precipitation in mm over 00–24 UTC of `valid_date`
- `lead_day = k` covers hours 24(k−1)…24k after the 00 UTC start
- ERA5 hourly values cover the hour *before* their time stamp; `era5_hourly_to_daily` handles this
- IMERG is regridded conservatively to the ERA5 0.25° grid; the `run` coordinate says Final or Late
- Heavy-rain day = above the grid point's 95th percentile of wet-day (≥ 1 mm) totals in ERA5 1991–2020

## Next (calendar)

- O1 scorecards: lead × region × season, AIFS vs IFS, against ERA5 → `rain/notebooks/`
- Fractions Skill Score; scores against IMERG as well as ERA5
- O2 heavy-rain event scores with 5-day block bootstrap (metrics from `c4`, by P3)
- H3: does the AIFS vs IFS ranking change when verified against IMERG?
- Case study: August 2025 monsoon floods, lead day 10 → day 1
