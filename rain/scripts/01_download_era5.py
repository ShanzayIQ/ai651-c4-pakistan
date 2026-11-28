"""Download ERA5 hourly total precipitation for the Pakistan box from Copernicus CDS.

    python rain/scripts/01_download_era5.py --period recent   # Feb 2025 - Oct 2026
    python rain/scripts/01_download_era5.py --period clim     # 1991 - 2020

Needs a CDS account and ~/.cdsapirc. One request per year (per month list for the
recent period). Requests wait in the CDS queue, sometimes for hours, so start early.
Files that already exist are skipped, so you can re-run after a failure.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

import cdsapi

from rainlib import cds_area
from c4.paths import CLIM_END_YEAR, CLIM_START_YEAR, raw_dir

ALL_DAYS = [f"{d:02d}" for d in range(1, 32)]
ALL_HOURS = [f"{h:02d}:00" for h in range(24)]


def jobs_for(period: str):
    """(label, year, months, days) for each request."""
    if period == "clim":
        # One extra day (1 Jan 2021) so that 31 Dec 2020 gets its 00:00 value
        jobs = [(str(y), y, list(range(1, 13)), ALL_DAYS)
                for y in range(CLIM_START_YEAR, CLIM_END_YEAR + 1)]
        jobs.append((f"{CLIM_END_YEAR + 1}-01-01", CLIM_END_YEAR + 1, [1], ["01"]))
        return jobs
    if period == "recent":
        return [
            ("2025-02_12", 2025, list(range(2, 13)), ALL_DAYS),
            ("2026-01_10", 2026, list(range(1, 11)), ALL_DAYS),
            # Runs started on 31 Oct verify up to 9 Nov (lead day 10), and
            # 10 Nov 00:00 closes 9 Nov
            ("2026-11-01_10", 2026, [11], [f"{d:02d}" for d in range(1, 11)]),
        ]
    raise ValueError(period)


def download(client, label, year, months, days, region, out_dir):
    target = out_dir / f"era5_tp_hourly_{region}_{label}.nc"
    if target.exists():
        return f"skip  {target.name}"
    tmp = target.with_suffix(".part")
    client.retrieve(
        "reanalysis-era5-single-levels",
        {
            "product_type": ["reanalysis"],
            "variable": ["total_precipitation"],
            "year": [str(year)],
            "month": [f"{m:02d}" for m in months],
            "day": days,
            "time": ALL_HOURS,
            "area": cds_area(region),
            "data_format": "netcdf",
            "download_format": "unarchived",
        },
        str(tmp),
    )
    tmp.rename(target)
    return f"done  {target.name}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--period", choices=["recent", "clim"], required=True)
    parser.add_argument("--region", default="pakistan")
    parser.add_argument("--parallel", type=int, default=4,
                        help="requests queued at CDS at the same time")
    args = parser.parse_args()

    out_dir = raw_dir("era5", args.region)
    client = cdsapi.Client()
    jobs = jobs_for(args.period)
    print(f"{len(jobs)} requests -> {out_dir}")
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        futures = [pool.submit(download, client, *job, args.region, out_dir) for job in jobs]
        for fut in as_completed(futures):
            try:
                print(fut.result())
            except Exception as exc:  # keep going; re-run later to fill gaps
                print(f"FAILED: {exc}")


if __name__ == "__main__":
    main()
