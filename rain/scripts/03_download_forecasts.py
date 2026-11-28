"""Download AIFS Single and IFS ENS control precipitation (00 UTC, days 1-10).

    python rain/scripts/03_download_forecasts.py --model aifs
    python rain/scripts/03_download_forecasts.py --model ifs_cf

Reads the ECMWF open-data archive on AWS. Only the `tp` field at steps
24, 48, ..., 240 h is fetched (byte ranges, not whole files). Each run is cropped
to the box and saved as a small NetCDF; the global GRIB is deleted.
Failed dates go to failed_dates.txt; re-running skips dates already saved.
"""
from __future__ import annotations

import argparse
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import xarray as xr
from ecmwf.opendata import Client

from rainlib import crop
from c4.paths import FORECAST_END, FORECAST_START, MAX_LEAD_DAYS, raw_dir

MODELS = {
    "aifs": {"model": "aifs-single", "stream": "oper", "type": "fc"},
    "ifs_cf": {"model": "ifs", "stream": "enfo", "type": "cf"},
}
STEPS = [24 * k for k in range(1, MAX_LEAD_DAYS + 1)]
_grib_lock = threading.Lock()  # ecCodes reading is not reliably thread-safe


def fetch_one(name: str, date: pd.Timestamp, region: str, out_dir: Path) -> str:
    target = out_dir / f"tp_{name}_{date:%Y%m%d}.nc"
    if target.exists():
        return "skip"
    cfg = MODELS[name]
    client = Client(source="aws", model=cfg["model"], resol="0p25")
    with tempfile.TemporaryDirectory() as tmp:
        grib = Path(tmp) / "tp.grib2"
        client.retrieve(date=f"{date:%Y%m%d}", time=0, stream=cfg["stream"],
                        type=cfg["type"], step=STEPS, param="tp", target=str(grib))
        with _grib_lock:
            with xr.open_dataset(grib, engine="cfgrib",
                                 backend_kwargs={"indexpath": ""}) as ds:
                tp = crop(ds["tp"], region).load()
    keep = {"step", "lat", "lon"}
    tp = tp.drop_vars([c for c in tp.coords if c not in keep])
    tp = tp.expand_dims(init_time=[date])
    tp.attrs = {"units": "m", "long_name": "precipitation accumulated since 00 UTC start",
                "model": cfg["model"]}
    tp.to_dataset(name="tp").to_netcdf(target)
    return "done"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(MODELS), required=True)
    parser.add_argument("--start", default=FORECAST_START)
    parser.add_argument("--end", default=FORECAST_END)
    parser.add_argument("--region", default="pakistan")
    parser.add_argument("--parallel", type=int, default=4)
    args = parser.parse_args()

    out_dir = raw_dir("forecasts", args.model, args.region)
    dates = pd.date_range(args.start, args.end, freq="D")
    print(f"{args.model}: {len(dates)} start dates -> {out_dir}")

    failed = []
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        futures = {pool.submit(fetch_one, args.model, d, args.region, out_dir): d
                   for d in dates}
        for i, fut in enumerate(as_completed(futures), 1):
            date = futures[fut]
            try:
                fut.result()
            except Exception as exc:
                failed.append(f"{date:%Y-%m-%d}  {type(exc).__name__}: {exc}")
            if i % 25 == 0:
                print(f"  {i}/{len(dates)}, failed so far: {len(failed)}")

    log = out_dir / "failed_dates.txt"
    log.write_text("\n".join(sorted(failed)) + ("\n" if failed else ""))
    print(f"done; {len(failed)} failed (see {log.name})")


if __name__ == "__main__":
    main()
