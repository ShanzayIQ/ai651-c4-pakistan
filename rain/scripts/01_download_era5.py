"""Download ERA5 hourly total precipitation for the Pakistan box from Copernicus CDS.

    python rain/scripts/01_download_era5.py --period recent   # Feb 2025 - Oct 2026
    python rain/scripts/01_download_era5.py --period clim     # 1991 - 2020

Needs a CDS account and ~/.cdsapirc. One request per year (per month list for the
recent period). Requests wait in the CDS queue, sometimes for hours, so start early.
Files that already exist are skipped, so you can re-run after a failure.

CDS only lets a user queue a few requests per dataset. If it says the queue is
full, the script waits and tries again, so it never needs to be watched.
Run one period at a time (clim first, then recent).
"""
from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import cdsapi

from rainlib import cds_area
from c4.paths import CLIM_END_YEAR, CLIM_START_YEAR, raw_dir

ALL_DAYS = [f"{d:02d}" for d in range(1, 32)]
ALL_HOURS = [f"{h:02d}:00" for h in range(24)]
QUEUE_FULL = "maximum number queued"  # CDS rejection text when too many requests wait
RETRY_WAIT_S = 120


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
    request = {
        "product_type": ["reanalysis"],
        "variable": ["total_precipitation"],
        "year": [str(year)],
        "month": [f"{m:02d}" for m in months],
        "day": days,
        "time": ALL_HOURS,
        "area": cds_area(region),
        "data_format": "netcdf",
        "download_format": "unarchived",
    }
    while True:
        try:
            client.retrieve("reanalysis-era5-single-levels", request, str(tmp))
            break
        except Exception as exc:
            if QUEUE_FULL not in str(exc).lower():
                raise
            print(f"  {label}: CDS queue full, trying again in {RETRY_WAIT_S // 60} min",
                  flush=True)
            time.sleep(RETRY_WAIT_S)
    tmp.replace(target)
    return f"done  {target.name}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--period", choices=["recent", "clim"], required=True)
    parser.add_argument("--region", default="pakistan")
    parser.add_argument("--parallel", type=int, default=2,
                        help="requests queued at CDS at the same time (CDS allows only a few)")
    args = parser.parse_args()

    out_dir = raw_dir("era5", args.region)
    client = cdsapi.Client()
    jobs = jobs_for(args.period)
    print(f"{len(jobs)} requests -> {out_dir}")
    pool = ThreadPoolExecutor(max_workers=args.parallel)
    pending = {pool.submit(download, client, *job, args.region, out_dir) for job in jobs}
    failed = 0
    try:
        while pending:
            # Waiting with a timeout keeps Ctrl+C working on Windows
            done, pending = wait(pending, timeout=1, return_when=FIRST_COMPLETED)
            for fut in done:
                try:
                    print(fut.result(), flush=True)
                except Exception as exc:  # keep going; re-run later to fill gaps
                    failed += 1
                    print(f"FAILED: {exc}", flush=True)
    except KeyboardInterrupt:
        print("stopped (Ctrl+C); finished files are kept. Requests already sent stay in "
              "the CDS queue: delete them under 'Your requests' on the CDS site.", flush=True)
        os._exit(130)
    pool.shutdown()
    print(f"finished; {failed} failed" + (" - run the same command again" if failed else ""))


if __name__ == "__main__":
    main()
