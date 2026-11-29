"""Download AIFS Single and IFS ENS control precipitation (00 UTC, days 1-10).

    python rain/scripts/03_download_forecasts.py --model aifs
    python rain/scripts/03_download_forecasts.py --model ifs_cf

Reads the ECMWF open-data archive from its Google Cloud mirror (`--source google`,
the default; the AWS copy resets connections from some networks). AIFS Single
files start on 2025-02-28; earlier dates are listed as failed, which is expected.
From 2026-05-13 the IFS control comes from stream oper (see CF_IN_OPER_FROM).
Only the `tp` field at steps
24, 48, ..., 240 h is fetched (byte ranges, not whole files). Each run is cropped
to the box and saved as a small NetCDF; the global GRIB is deleted.
Failed dates go to failed_dates.txt; re-running skips dates already saved.
"""
from __future__ import annotations

import argparse
import os
import tempfile
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import pandas as pd
import xarray as xr
from ecmwf.opendata import Client

from rainlib import UPGRADE_FIRST_RUN, crop
from c4.paths import FORECAST_END, FORECAST_START, MAX_LEAD_DAYS, raw_dir

MODELS = {
    "aifs": {"model": "aifs-single", "stream": "oper", "type": "fc"},
    "ifs_cf": {"model": "ifs", "stream": "enfo", "type": "cf"},
}
# IFS Cycle 50r1 merged HRES and the ENS control: from its first run the control is
# sent as stream=oper, type=fc, and enfo holds only members 1-50.
CF_IN_OPER_FROM = UPGRADE_FIRST_RUN
STEPS = [24 * k for k in range(1, MAX_LEAD_DAYS + 1)]
MM_UNITS = {"kg m**-2", "kg m-2", "kg/m2", "mm"}
_grib_lock = threading.Lock()  # ecCodes reading is not reliably thread-safe


def fetch_one(name: str, date: pd.Timestamp, region: str, out_dir: Path,
              source: str = "google") -> str:
    target = out_dir / f"tp_{name}_{date:%Y%m%d}.nc"
    if target.exists():
        return "skip"
    cfg = dict(MODELS[name])
    if name == "ifs_cf" and date >= CF_IN_OPER_FROM:
        cfg.update(stream="oper", type="fc")
    client = Client(source=source, model=cfg["model"], resol="0p25")
    with tempfile.TemporaryDirectory() as tmp:
        grib = Path(tmp) / "tp.grib2"
        client.retrieve(date=f"{date:%Y%m%d}", time=0, stream=cfg["stream"],
                        type=cfg["type"], step=STEPS, param="tp", target=str(grib))
        with _grib_lock:
            with xr.open_dataset(grib, engine="cfgrib",
                                 backend_kwargs={"indexpath": ""}) as ds:
                tp = crop(ds["tp"], region).load()
    # IFS gives tp in m, AIFS in kg m-2 (= mm); store everything in m
    units = tp.attrs.get("units", "m")
    if units in MM_UNITS:
        tp = tp / 1000.0
    elif units != "m":
        raise ValueError(f"unexpected tp units {units!r}")
    keep = {"step", "lat", "lon"}
    tp = tp.drop_vars([c for c in tp.coords if c not in keep])
    tp = tp.expand_dims(init_time=[date])
    tp.attrs = {"units": "m", "long_name": "precipitation accumulated since 00 UTC start",
                "model": cfg["model"], "stream": cfg["stream"], "type": cfg["type"]}
    # Write under another name first so a killed run never leaves a half file
    part = target.with_suffix(".part")
    tp.to_dataset(name="tp").to_netcdf(part)
    part.replace(target)
    return "done"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(MODELS), required=True)
    parser.add_argument("--start", default=FORECAST_START)
    parser.add_argument("--end", default=FORECAST_END)
    parser.add_argument("--region", default="pakistan")
    # The AWS bucket answers "503 Slow Down" when one computer sends too much at
    # once, so keep this small (both models together: 2 + 2 is fine).
    parser.add_argument("--parallel", type=int, default=2)
    parser.add_argument("--source", default="google", choices=["google", "aws", "azure"])
    args = parser.parse_args()

    out_dir = raw_dir("forecasts", args.model, args.region)
    dates = pd.date_range(args.start, args.end, freq="D")
    already = sum((out_dir / f"tp_{args.model}_{d:%Y%m%d}.nc").exists() for d in dates)
    print(f"{args.model}: {len(dates)} start dates, {already} already saved -> {out_dir}",
          flush=True)

    failed = []
    pool = ThreadPoolExecutor(max_workers=args.parallel)
    futures = {pool.submit(fetch_one, args.model, d, args.region, out_dir, args.source): d
               for d in dates}
    pending, i = set(futures), 0
    try:
        while pending:
            # Waiting with a timeout keeps Ctrl+C working on Windows
            done, pending = wait(pending, timeout=1, return_when=FIRST_COMPLETED)
            for fut in done:
                i += 1
                date = futures[fut]
                try:
                    if fut.result() == "done":
                        print(f"  {i}/{len(dates)}  {date:%Y-%m-%d} saved  "
                              f"({pd.Timestamp.now():%H:%M})", flush=True)
                except Exception as exc:
                    failed.append(f"{date:%Y-%m-%d}  {type(exc).__name__}: {exc}")
                    print(f"  {i}/{len(dates)}  {date:%Y-%m-%d} FAILED: "
                          f"{type(exc).__name__}", flush=True)
    except KeyboardInterrupt:
        print("stopped (Ctrl+C); saved files are kept - run the same command to continue",
              flush=True)
        os._exit(130)
    pool.shutdown()

    log = out_dir / "failed_dates.txt"
    log.write_text("\n".join(sorted(failed)) + ("\n" if failed else ""))
    print(f"finished; {len(failed)} failed (see {log.name})"
          + (" - run the same command again to retry them" if failed else ""))


if __name__ == "__main__":
    main()
