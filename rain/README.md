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
| 8 | `python rain/scripts/08_scorecards.py` | O1 scorecards: tables `o1_*.csv` and figures `fig_o1_*.png` in `results/rain/` | ~3 min |
| 9 | `python rain/scripts/09_differences_h3.py` | AIFS − IFS with 95% intervals (`o1_differences.csv`); H3 (`h3_ranking.csv`) | ~2 min |
| 10 | `python rain/scripts/10_o2_heavy_rain.py` | O2 heavy-rain scores with 95% intervals (`o2_heavy_rain.csv`) | ~2 min |
| 11 | `python rain/scripts/11_case_august2025.py` | August 2025 flood case study, lead day 10 → 1 | ~1 min |

Steps 8–11 need only steps 4–6 (and step 7 for step 10). Until the 1991–2020 download
is done, run step 5 with `--skip-clim` and step 7 with `--provisional`: thresholds from
ERA5 of the verification period, a first look only. Step 10 switches to the 1991–2020
thresholds by itself once step 7 has made them. After new data arrives, rerun:

```
python rain/scripts/05_obs_daily.py --skip-clim
python rain/scripts/06_align.py
python rain/scripts/07_heavy_rain_labels.py --provisional
python rain/scripts/08_scorecards.py
python rain/scripts/09_differences_h3.py
python rain/scripts/10_o2_heavy_rain.py
python rain/scripts/11_case_august2025.py
```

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
- Regions: the shared masks in `c4.masks`: Pakistan land (Natural Earth, 1306 points) and
  inside it the Indus plains (498), coastal Sindh (75), Balochistan (509) and the northern
  mountains (224). They need `$C4_DATA/shared/era5_static_pakistan.nc` (from P3); without
  it Khyber Pakhtunkhwa is split by latitude instead and the counts are different
- Seasons by valid date: DJF, MAM, JJAS, ON; periods before / after the 13 May 2026 upgrade
- ERA5 and IMERG are scored on the same days and points (`--sample each` to turn off)
- Helpers in `scorelib.py`, tested in `rain/tests/test_scorelib.py`; shared regions and
  row groups in `rainverify.py`; figures in `rainfigs.py`

## Confidence intervals, O2, H3, case study (steps 9–11)

- 95% intervals: 5-day moving-block bootstrap over start dates, 1000 draws, the same
  draws for both models and both observation sets (paired differences)
- O2 events: above the wet-day 95th percentile (ERA5 thresholds, also used against
  IMERG), and ≥ 25 and ≥ 50 mm/day; scores: hit rate, false alarm ratio, frequency
  bias, CSI, SEDI
- H3: the AIFS − IFS difference against ERA5 and against IMERG, and the gap between them
- Case study: wettest Pakistan-mean day of August 2025 in the observations
  (`--date` to choose another), maps from lead day 10 to 1 and daily series

## Still to do

- All downloads are complete (ERA5 1991–2020 since 6 Dec 2026); thresholds and O2
  scores use 1991–2020 since 7 Dec 2026, so `--provisional` is no longer needed
- Steps 8–10 use the shared sub-region masks from P3 since 21 Dec 2026
