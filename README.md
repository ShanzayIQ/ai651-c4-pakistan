# AI651 C4 â€” How good are AI forecasts where we live?

Do ECMWF's AI model (AIFS) and its physics model (IFS) hold up over Pakistan,
especially for **heatwaves** and **monsoon rain**? We verify both against ERA5
(and IMERG for rain), diagnose where they fail, and test a small correction model.

## Team, branches and folders

| Person | Work | Branch | Folder you own |
|---|---|---|---|
| P1 | Temperature & heatwaves | `p1-temperature` | `temperature/`, `results/temperature/` |
| P2 | Rain & monsoon | `p2-rain` | `rain/`, `results/rain/` |
| P3 | Shared tools & model | `p3-model` | `src/c4/`, `model/`, `results/model/` |

Rules:
- Only edit your own folders. Changes to shared code in `src/c4/` go through P3.
- `main` must always work. It only changes through Pull Requests.
- **Never commit data** (`.nc`, `.grib`, `.zarr`). Data lives in the shared Drive folder.

## Setup (once per computer)

1. Install [Miniforge](https://github.com/conda-forge/miniforge) (conda that uses conda-forge;
   needed on Windows for `cfgrib`/`eccodes`).
2. Create the environment from the repo folder:
   ```
   conda env create -f environment.yml
   conda activate c4
   ```
   This also installs the shared `c4` package (`src/c4/`) in editable mode.
3. Strip notebook outputs before every commit (keeps diffs small):
   ```
   nbstripout --install
   ```
4. Point `C4_DATA` at your copy of the shared data folder (Windows, then open a new terminal):
   ```
   setx C4_DATA "G:\My Drive\AI651-C4\data"
   ```
   On Colab: `import os; os.environ["C4_DATA"] = "/content/drive/MyDrive/AI651-C4/data"`.
5. Credentials stay in your home folder, never in the repo:
   - Copernicus CDS: `~/.cdsapirc` (from your CDS profile page)
   - NASA Earthdata: `~/.netrc` or `earthaccess.login()` prompt

## Git workflow

```
git switch p2-rain            # work on your own branch
git add rain results/rain
git commit -m "rain: ..."
git push

git fetch origin              # get the latest shared code
git merge origin/main
```

At each handoff open a Pull Request from your branch into `main` on GitHub,
a teammate takes a quick look, then merge.

Handoffs: **Nov 18** utils + masks (P3) Â· **Nov 20** aligned temperature and rain data (P1, P2) Â·
**Nov 27** core results Â· **Nov 30** mid-project update Â· **Dec 12** all results final Â·
**Dec 22** final report + code.

## Data conventions (agreed at kickoff)

| Item | Convention |
|---|---|
| Grid | ERA5 0.25Â°, latitude **ascending**, longitude âˆ’180â€¦180 |
| Region | `c4.paths.REGIONS["pakistan"]` box; sub-region masks from `src/c4/` |
| Forecasts | 00 UTC runs, Feb 2025 â€“ Oct 2026, AIFS Single and IFS ENS control |
| Dimension names | `init_time`, `lead_day` (1â€“10), `valid_date`, `lat`, `lon` |
| Precipitation | `tp24`, mm per 24 h, window 00â€“24 UTC of `valid_date` |
| Temperature | `t2m` in Â°C; daily `tmax` in Â°C |
| File names | `<variable>_<source>_<region>_<period>.zarr`, e.g. `tp24_aifs_pakistan_2025-02_2026-10.zarr` |
| Data folder | `$C4_DATA/raw/` downloads Â· `$C4_DATA/processed/` Zarr stores Â· `$C4_DATA/shared/` handoff files |

`lead_day = k` means the forecast accumulated from hour 24(kâˆ’1) to 24k after the
00 UTC start, so `valid_date = init_time + (k âˆ’ 1) days`.

## Layout

```
src/c4/        shared code (paths, masks, metrics) â€” P3
temperature/   P1 scripts and notebooks
rain/          P2 scripts and notebooks
model/         P3 correction models
results/       small CSV tables and PNG figures only
report/        mid-project update, final report, slides
```
