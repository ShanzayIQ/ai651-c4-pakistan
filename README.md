# AI651 C4 — How good are AI forecasts where we live?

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

Handoffs: **Nov 18** utils + masks (P3) · **Nov 20** aligned temperature and rain data (P1, P2) ·
**Nov 27** core results · **Nov 30** mid-project update · **Dec 12** all results final ·
**Dec 22** final report + code.

## Data conventions (agreed at kickoff)

| Item | Convention |
|---|---|
| Grid | ERA5 0.25°, latitude **ascending**, longitude −180…180 |
| Region | `c4.paths.REGIONS["pakistan"]` box; sub-region masks from `src/c4/` |
| Forecasts | 00 UTC runs, Feb 2025 – Oct 2026, AIFS Single and IFS ENS control |
| Dimension names | `init_time`, `lead_day` (1–10), `valid_date`, `lat`, `lon` |
| Precipitation | `tp24`, mm per 24 h, window 00–24 UTC of `valid_date` |
| Temperature | `t2m` in °C; daily `tmax` in °C |
| File names | `<variable>_<source>_<region>_<period>.zarr`, e.g. `tp24_aifs_pakistan_2025-02_2026-10.zarr` |
| Data folder | `$C4_DATA/raw/` downloads · `$C4_DATA/processed/` Zarr stores · `$C4_DATA/shared/` handoff files |

`lead_day = k` means the forecast accumulated from hour 24(k−1) to 24k after the
00 UTC start, so `valid_date = init_time + (k − 1) days`.

## Layout



```
src/c4/        shared code (paths, masks, metrics) — P3
temperature/   P1 scripts and notebooks
rain/          P2 scripts and notebooks
model/         P3 correction models
results/       small CSV tables and PNG figures only
report/        mid-project update, final report, slides
```

## Reproducing the results (final submission)

The final report is in `report/`. Every number in it comes from the scripts and result files below.
Data are not in the repo (see Setup, step 4): set `C4_DATA` to the shared data folder first.

Run the three parts in this order. Each folder's own README gives the exact steps.

| Step | What it produces | Instructions | Results |
|---|---|---|---|
| 1. Temperature verification (O1, O2, H2): AIFS vs IFS vs persistence and climatology, regions, heatwaves, sampling gap | Tmax scores and bootstrap intervals; 1991–2020 p95 thresholds | `temperature/README.md` (scripts in `temperature/scripts/`, notebooks in `temperature/notebooks/`) | `temperature/results/`, `temperature/figures/` |
| 2. Rain verification (O1, O2, H3): AIFS vs IFS against ERA5 and IMERG, heavy-rain scores, August 2025 case | Rain scorecards, differences with intervals, heavy-rain table | `rain/README.md` (numbered scripts in `rain/scripts/`) | `results/rain/` |
| 3. Corrections and diagnosis (O3, O4): baselines, U-Net, flat and two-level GNNs, distributional rain, joint scoring, H1/H2 figures | Prediction files in `$C4_DATA/processed/final/`, all comparison tables and figures | `final/README.md` (uses the shared masks in `src/c4/` and the mid-project U-Net code in `model/`, see `model/README.md`) | `results/final/` |

Step 3 on one GPU, in a PowerShell window with the training environment active (`final/environment-train.yml`):

```
python -m pytest -q final\tests
& .\final\run_all.ps1 check       # environment, tests, one-epoch smoke runs
& .\final\run_all.ps1 export      # raw AIFS/IFS, baselines, saved U-Nets as prediction files
& .\final\run_all.ps1 temp        # flat GNN, temperature (with and without IFS input), 3 seeds
& .\final\run_all.ps1 rain        # flat GNN, rain (median head, 3 seeds; squared-error run)
& .\final\run_all.ps1 dist        # flat GNN, rain, 8-quantile head, 3 seeds
& .\final\run_all.ps1 hiertemp    # two-level GNN, temperature
& .\final\run_all.ps1 hierrain    # two-level GNN, rain
& .\final\run_all.ps1 unetq       # U-Net with the same 8-quantile head
& .\final\run_all.ps1 compare     # common-case scoring, headline tables
python final\pairs.py --variable temperature --obs era5
python final\pairs.py --variable rain --obs era5
python final\pairs.py --variable rain --obs imerg
python final\extras.py            # CRPS and calibration, H1 terrain, H2 hot days, case studies
```

Training runs take 2–11 minutes each on an RTX 4090.
