"""Download IMERG V07 daily precipitation from NASA GES DISC and crop it.

    python rain/scripts/02_download_imerg.py

Uses the Final run where it exists and the Late run for the most recent days
(the Final run is published about 3.5 months late). Each global file is cropped
to the box, saved small, and the global file deleted. Needs a NASA Earthdata
account (earthaccess asks for it the first time, or reads ~/.netrc).
"""
from __future__ import annotations

import argparse
import re
import tempfile
from pathlib import Path

import earthaccess
import pandas as pd
import xarray as xr

from rainlib import crop
from c4.paths import FORECAST_END, FORECAST_START, raw_dir

PRODUCTS = {"final": "GPM_3IMERGDF", "late": "GPM_3IMERGDL"}
DATE_RE = re.compile(r"3IMERG\.(\d{8})-S")
EULA_HELP = """
NASA refused the download: the GES DISC data licence (EULA) is not accepted yet.
  1. Log in at https://urs.earthdata.nasa.gov/profile
  2. Applications -> Authorized Apps -> Approve More Applications
  3. Search "NASA GESDISC DATA ARCHIVE", click Approve and accept the EULA
Then run this script again.
"""


def granule_date(granule) -> str | None:
    for link in granule.data_links():
        m = DATE_RE.search(link)
        if m:
            return m.group(1)
    return None


def crop_file(path: Path, date: str, run: str, region: str) -> xr.Dataset:
    with xr.open_dataset(path, decode_times=False) as ds:
        name = "precipitation" if "precipitation" in ds else "precipitationCal"
        da = ds[name].isel(time=0, drop=True)
        units = da.attrs.get("units", "")
        if "hr" in units:  # mm/hr daily-mean rate -> mm per day
            da = da * 24.0
        da = crop(da, region).transpose("lat", "lon").load()
    da = da.expand_dims(valid_date=[pd.Timestamp(date)])
    da.attrs = {"units": "mm", "source": f"IMERG V07 {run} run ({PRODUCTS[run]})",
                "original_units": units}
    return da.rename("tp24").to_dataset()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default=FORECAST_START)
    # Runs started on the last day verify 9 days later (lead day 10)
    last_valid = (pd.Timestamp(FORECAST_END) + pd.Timedelta(days=9)).strftime("%Y-%m-%d")
    parser.add_argument("--end", default=last_valid)
    parser.add_argument("--region", default="pakistan")
    args = parser.parse_args()

    out_dir = raw_dir("imerg", args.region)
    earthaccess.login(persist=True)

    wanted = {d.strftime("%Y%m%d") for d in pd.date_range(args.start, args.end)}
    have = {p.name.split("_")[-1][:8] for p in out_dir.glob("imerg_*_*.nc")}

    for run in ("final", "late"):
        missing = wanted - have
        if not missing:
            break
        granules = earthaccess.search_data(short_name=PRODUCTS[run], version="07",
                                           temporal=(args.start, args.end))
        todo = [(granule_date(g), g) for g in granules]
        todo = [(d, g) for d, g in todo if d in missing]
        print(f"{run}: {len(todo)} of {len(missing)} missing days available")
        for i, (date, granule) in enumerate(sorted(todo, key=lambda x: x[0]), 1):
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    files = earthaccess.download([granule], local_path=tmp,
                                                 show_progress=False)
                    ds = crop_file(Path(files[0]), date, run, args.region)
            except Exception as exc:
                if "eula" in f"{type(exc).__name__} {exc}".lower():
                    raise SystemExit(EULA_HELP) from None
                print(f"  {run} {date} FAILED: {type(exc).__name__}: {exc}", flush=True)
                continue
            ds.to_netcdf(out_dir / f"imerg_{run}_{date}.nc")
            have.add(date)
            if i % 25 == 0:
                print(f"  {run}: {i}/{len(todo)} (last {date})", flush=True)

    still_missing = sorted(wanted - have)
    print(f"done; {len(still_missing)} days still missing"
          + (f": {still_missing[:10]} ..." if still_missing else ""))


if __name__ == "__main__":
    main()
