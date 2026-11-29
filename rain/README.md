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
| 8 | `python rain/scripts/08_scorecards.py` | O1 scorecards: tables `o1_*.csv` and figures `fig_o1_*.png` in `results/rain/` | minutes |

Step 5 can run before the climatology is in: `05_obs_daily.py --skip-clim`. Step 8 needs
only steps 4–6, not the climatology.

Steps 1, 2 and 3 are independent; run them in separate terminals at the same time.
CDS keeps only ~2 queued requests per user, so step 1 prints "CDS queue full" and
waits; that is normal. Forecasts come from the Google Cloud mirror of ECMWF open
data (AWS resets connections from some networks); AIFS Single starts on 2025-02-28.
AIFS stores `tp` in mm and IFS in m; step 3 saves both in m.
On 12 May 2026 ECMWF switched to IFS Cycle 50r1 and AIFS Single v2. From then on the
IFS ENS control is published as `stream=oper, type=fc` (HRES and control were merged),
so step 3 reads it from there for start dates from 13 May 2026. Both models change
on that date, so scores before and after it should also be shown separately.
Every download script skips files it already has, so just re-run it after a failure.
Step 3 lists dates it could not get in `failed_dates.txt`.

Check the helpers on fake data any time: `pytest rain/tests`

## Conventions used here

- `tp24` = precipitation in mm over 00–24 UTC of `valid_date`
- `lead_day = k` covers hours 24(k−1)…24k after the 00 UTC start
- ERA5 hourly values cover the hour *before* their time stamp; `era5_hourly_to_daily` handles this
- IMERG is regridded conservatively to the ERA5 0.25° grid; the `run` coordinate says Final or Late
- Heavy-rain day = above the grid point's 95th percentile of wet-day (≥ 1 mm) totals in ERA5 1991–2020

## Scores (step 8)

- Continuous: bias, MAE, RMSE, correlation; yes/no at ≥ 1, 10, 25 mm/day: hit rate,
  false alarm rate and ratio, frequency bias, CSI, SEDI; FSS at ~25, 125, 275 km
- Pooled over grid points (cos-latitude weighted) and start dates, per lead day
- Regions: Pakistan land (Natural Earth) and north (≥ 32° N), central (28–32° N),
  south (< 28° N) inside it, until the shared masks from P3 exist
- Seasons by valid date: DJF, MAM, JJAS, ON; periods before / after the 13 May 2026 upgrade
- ERA5 and IMERG are scored on the same days and points (`--sample each` to turn off)
- Helpers in `scorelib.py`, tested in `rain/tests/test_scorelib.py`

## Next (calendar)

- O2 heavy-rain event scores with 5-day block bootstrap (metrics from `c4`, by P3)
- H3: does the AIFS vs IFS ranking change when verified against IMERG?
- Case study: August 2025 monsoon floods, lead day 10 → day 1
