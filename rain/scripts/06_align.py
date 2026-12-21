"""Put forecasts and observations side by side: the rain handoff file for P3.

    python rain/scripts/06_align.py

Output: $C4_DATA/shared/rain_aligned_<region>.zarr with
  tp24_aifs, tp24_ifs_cf     forecasts          (init_time, lead_day, lat, lon)
  tp24_era5, tp24_imerg      observed, same valid date for every forecast
  valid_date                 2-D coordinate (init_time, lead_day)
Only start dates present for BOTH models are kept, so the comparison is fair.
All values in mm per 24 h (00-24 UTC).
"""
from __future__ import annotations

import argparse

import xarray as xr

from rainlib import obs_at_forecast_dates
from c4.paths import processed_dir, shared_dir


def open_forecast(model: str, region: str) -> xr.DataArray:
    # Newest store wins: step 4 run on a partial download leaves a store with a shorter tag
    stores = sorted(processed_dir().glob(f"tp24_{model}_{region}_*.zarr"),
                    key=lambda p: p.stat().st_mtime)
    if not stores:
        raise SystemExit(f"no {model} store: run 04_forecast_24h.py --model {model}")
    print(f"{model}: {stores[-1].name}")
    return xr.open_zarr(stores[-1])["tp24"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", default="pakistan")
    args = parser.parse_args()
    r = args.region

    aifs = open_forecast("aifs", r)
    ifs = open_forecast("ifs_cf", r)
    common = sorted(set(aifs.init_time.values) & set(ifs.init_time.values))
    aifs = aifs.sel(init_time=common).drop_vars("valid_date").load()
    ifs = ifs.sel(init_time=common).drop_vars("valid_date").load()
    print(f"{len(common)} start dates with both models")

    era5 = xr.open_zarr(processed_dir() / f"tp24_era5_{r}_recent.zarr")["tp24"].load()
    out = xr.Dataset({
        "tp24_aifs": aifs,
        "tp24_ifs_cf": ifs,
        "tp24_era5": obs_at_forecast_dates(era5, aifs),
    })
    imerg_store = processed_dir() / f"tp24_imerg_{r}_recent.zarr"
    if imerg_store.exists():
        imerg = xr.open_zarr(imerg_store)["tp24"].drop_vars("run", errors="ignore").load()
        out["tp24_imerg"] = obs_at_forecast_dates(imerg, aifs)
    else:
        print("IMERG store missing; aligned file has ERA5 only")

    out.attrs = {"units": "mm per 24 h (00-24 UTC)",
                 "note": "lead_day k covers hours 24(k-1)..24k after the 00 UTC start"}
    target = shared_dir() / f"rain_aligned_{r}.zarr"
    out.chunk({"init_time": 100}).to_zarr(target, mode="w")
    print(f"-> {target}")


if __name__ == "__main__":
    main()
