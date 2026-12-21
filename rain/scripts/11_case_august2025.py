"""Case study: the August 2025 monsoon floods, from lead day 10 to lead day 1.

    python rain/scripts/11_case_august2025.py
    python rain/scripts/11_case_august2025.py --date 2025-08-15

How did AIFS and IFS forecast the wettest day of August 2025 over Pakistan as it got
closer? By default the day is the one with the most rain in the observations
(IMERG, or ERA5 when it is there), averaged over the Pakistan land mask.
Each lead day k uses the run started k-1 days before that day.

Writes to results/rain/:
  case_aug2025_series.csv   Pakistan-mean daily rain, 1 Aug - 10 Sep 2025, observed and
                            forecast at lead days 1, 3, 5, 10
  case_aug2025_peak.csv     per model and lead day: Pakistan-mean rain on the peak day,
                            pattern correlation and FSS (>= 25 mm, ~125 km) vs each obs
  fig_case_aug2025_series.png, fig_case_aug2025_maps.png
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import xarray as xr

from rainverify import MODELS, OBS, RESULTS, load_aligned, obs_names, region_masks
from scorelib import fss

WINDOW = ("2025-08-01", "2025-09-10")
SERIES_LEADS = [1, 3, 5, 10]
MAP_LEADS = [10, 7, 5, 3, 1]
FSS_MM, FSS_WINDOW = 25.0, 5


def by_valid_date(fc: xr.DataArray, lead: int) -> xr.DataArray:
    """Forecast at one lead day, indexed by the day it is valid for."""
    d = fc.sel(lead_day=lead)
    valid = d["valid_date"].values
    d = d.drop_vars(["valid_date", "lead_day"], errors="ignore")
    return d.assign_coords(init_time=valid).rename(init_time="valid_date")


def area_mean(da: xr.DataArray, weights: xr.DataArray) -> xr.DataArray:
    w = weights.where(da.notnull(), 0)
    return (da.fillna(0) * w).sum(["lat", "lon"]) / w.sum(["lat", "lon"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", default="pakistan")
    parser.add_argument("--date", help="day to study (default: wettest day in August 2025)")
    args = parser.parse_args()

    ds = load_aligned(args.region, "each")
    obs_list = obs_names(ds)
    mask = region_masks(ds["lat"], ds["lon"])["pakistan"]
    weights = mask * np.cos(np.deg2rad(ds["lat"]))

    # Observed daily fields come from the lead-day-1 slot, which holds every valid date
    observed = {o: by_valid_date(ds[f"tp24_{o}"], 1).sel(valid_date=slice(*WINDOW))
                for o in obs_list}
    observed = {o: v for o, v in observed.items() if bool(v.notnull().any())}
    if not observed:
        raise SystemExit("no observations for August 2025 yet")
    main_obs = "era5" if "era5" in observed else next(iter(observed))

    series = {f"{OBS[o]} observed": area_mean(v, weights) for o, v in observed.items()}
    for model, label in MODELS.items():
        for lead in SERIES_LEADS:
            f = by_valid_date(ds[f"tp24_{model}"], lead).sel(valid_date=slice(*WINDOW))
            series[f"{label} lead {lead}"] = area_mean(f, weights)
    table = pd.DataFrame({k: v.to_series() for k, v in series.items()})
    table.index.name = "valid_date"

    aug = table.loc["2025-08-01":"2025-08-31", f"{OBS[main_obs]} observed"]
    peak = pd.Timestamp(args.date) if args.date else aug.idxmax()
    print(f"peak day {peak:%Y-%m-%d} ({OBS[main_obs]} Pakistan mean "
          f"{table.loc[peak, f'{OBS[main_obs]} observed']:.1f} mm)")

    rows, maps = [], {}
    for model, label in MODELS.items():
        for lead in range(1, 11):
            init = peak - pd.Timedelta(days=lead - 1)
            if init not in ds.indexes["init_time"]:
                continue
            f = ds[f"tp24_{model}"].sel(init_time=init, lead_day=lead)
            maps[model, lead] = f
            for o, field in observed.items():
                ob = field.sel(valid_date=peak)
                ok = mask & f.notnull() & ob.notnull()
                corr = np.corrcoef(f.values[ok.values], ob.values[ok.values])[0, 1]
                score = fss(f.expand_dims(t=1), ob.expand_dims(t=1), FSS_MM, FSS_WINDOW,
                            ["t", "lat", "lon"], mask=mask)
                rows.append({"model": label, "lead_day": lead, "init_time": init.date(),
                             "obs": OBS[o],
                             "fc_mean_mm": float(area_mean(f, weights)),
                             "obs_mean_mm": float(area_mean(ob, weights)),
                             "pattern_corr": corr, "fss_25mm_125km": float(score)})
    peak_table = pd.DataFrame(rows)

    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / "case_aug2025_series.csv", float_format="%.3f")
    peak_table.to_csv(RESULTS / "case_aug2025_peak.csv", index=False, float_format="%.3f")
    print(peak_table[peak_table.obs == OBS[main_obs]].to_string(index=False))

    from rainfigs import case_maps_figure, case_series_figure
    case_series_figure(table, peak, RESULTS / "fig_case_aug2025_series.png")
    case_maps_figure({o: v.sel(valid_date=peak) for o, v in observed.items()}, maps, mask,
                     peak, RESULTS / "fig_case_aug2025_maps.png")
    print(f"figures -> {RESULTS}")


if __name__ == "__main__":
    main()
