"""Turn accumulated forecast precipitation into 24 h totals (mm) and save Zarr.

    python rain/scripts/04_forecast_24h.py --model aifs
    python rain/scripts/04_forecast_24h.py --model ifs_cf

Output: $C4_DATA/processed/tp24_<model>_2025-02_2026-10.zarr
with dims (init_time, lead_day, lat, lon).
"""
from __future__ import annotations

import argparse

import xarray as xr

from rainlib import add_valid_date, forecast_accum_to_daily
from c4.paths import processed_dir, raw_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["aifs", "ifs_cf"], required=True)
    parser.add_argument("--region", default="pakistan")
    args = parser.parse_args()

    files = sorted(raw_dir("forecasts", args.model, args.region).glob("tp_*.nc"))
    if not files:
        raise SystemExit("no files found: run 03_download_forecasts.py first")
    ds = xr.open_mfdataset(files, combine="nested", concat_dim="init_time")
    daily = forecast_accum_to_daily(ds["tp"]).astype("float32")
    daily = add_valid_date(daily).transpose("init_time", "lead_day", "lat", "lon")
    daily.attrs["model"] = args.model

    first, last = daily.init_time.values[[0, -1]]
    tag = f"{str(first)[:7]}_{str(last)[:7]}"
    out = processed_dir() / f"tp24_{args.model}_{args.region}_{tag}.zarr"
    daily.to_dataset().chunk({"init_time": 100}).to_zarr(out, mode="w")
    print(f"{daily.sizes['init_time']} runs -> {out}")


if __name__ == "__main__":
    main()
