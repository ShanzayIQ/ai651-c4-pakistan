"""Paired comparisons between model FAMILIES (seeds averaged), with 95% block-bootstrap intervals.

    python final/pairs.py --variable temperature
    python final/pairs.py --variable rain --obs era5
    python final/pairs.py --variable rain --obs imerg

compare.py gives each run's interval against raw AIFS or the seasonal baseline. To say whether
the GNN is better or worse than the U-Net, the difference between the two has to be resampled
itself. Here, for every pair (A, B) below:
  RMSE of a family  = mean over its seeds of (RMSE averaged over lead days 1-10)
  difference        = RMSE(A) - RMSE(B); negative = A is better
  interval          = 5-day moving-block bootstrap of start dates, 1000 draws, the SAME draws for
                      every run (paired), exactly the cases, masks and draws of compare.py
for Pakistan and each sub-region.
Writes results/final/<variable>_<obs>_pairs.csv and prints the Pakistan rows.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from c4.metrics import block_bootstrap_indices, continuous_from_sums, continuous_sums, resample_sums  # noqa: E402

PAIRS = {
    "temperature": [
        ("temp_gnn_mse", "temp_unet_mse"), ("temp_hgnn_mse", "temp_unet_mse"), ("temp_hgnn_mse", "temp_gnn_mse"),
        ("temp_gnn_mse_ifs", "temp_unet_mse_ifs"), ("temp_hgnn_mse_ifs", "temp_unet_mse_ifs"),
        ("temp_hgnn_mse_ifs", "temp_gnn_mse_ifs"),
        ("temp_unet_mse", "temp_bias_correction"), ("temp_gnn_mse", "temp_bias_correction"),
        ("temp_hgnn_mse", "temp_bias_correction"), ("temp_unet_mse_ifs", "temp_bias_correction"),
        ("temp_gnn_mse_ifs", "temp_bias_correction"), ("temp_hgnn_mse_ifs", "temp_bias_correction"),
        ("temp_unet_mse_ifs", "temp_unet_mse"), ("temp_gnn_mse_ifs", "temp_gnn_mse"),
        ("temp_hgnn_mse_ifs", "temp_hgnn_mse"),
    ],
    "rain": [
        ("gnn_quantile_amount10mm", "unet_quantile_amount10mm"),
        ("hgnn_quantile_amount10mm", "unet_quantile_amount10mm"),
        ("hgnn_quantile_amount10mm", "gnn_quantile_amount10mm"),
        ("gnn_mse", "unet_mse_heavy1x"),
        ("unet_quantile_amount10mm", "linear_scaling"), ("gnn_quantile_amount10mm", "linear_scaling"),
        ("hgnn_quantile_amount10mm", "linear_scaling"), ("gnn_mq_amount10mm", "gnn_quantile_amount10mm"),
        ("hgnn_mq_amount10mm", "hgnn_quantile_amount10mm"),
        ("gnn_mq_amount10mm", "unet_mq_amount10mm"), ("unet_mq_amount10mm", "unet_quantile_amount10mm"),
    ],
}
N_BOOT, BLOCK = 1000, 5


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--variable", choices=["rain", "temperature"], default="temperature")
    p.add_argument("--obs", choices=["era5", "imerg"], default="era5")
    p.add_argument("--sample", choices=["common", "each"], default="common")
    a = p.parse_args(argv)
    rain = a.variable == "rain"

    import modeldata as md
    import scoring as S

    v = md.VARS[a.variable]
    ds = md.load_aligned(a.variable)
    test = md.select(ds, "test")
    obs = test[v[a.obs]]
    if rain and a.sample == "common":
        obs = obs.where(test[v["era5"]].notnull() & test[v["imerg"]].notnull())

    preds = {m: da for m, da in common.load_preds(a.variable).items() if "SMOKE" not in da.attrs.get("tag", "")
             and not da.attrs.get("tag", "").endswith("_qsel")}
    aligned = {m: common.on_grid(da.reindex(init_time=test["init_time"].values), test) for m, da in preds.items()}
    methods = S.common_cases(aligned, obs)                     # identical cases to compare.py
    obs_c = obs.where(methods["AIFS"].notnull())
    fam = {m: preds[m].attrs.get("family", m) for m in methods}
    weights = S.region_weights(test)
    idx = block_bootstrap_indices(test.sizes["init_time"], block=BLOCK, n_boot=N_BOOT)

    # per run: point RMSE and bootstrap RMSE, averaged over lead days, per region
    point, boot = {}, {}
    for m, f in methods.items():
        s = continuous_sums(f, obs_c, ("lat", "lon"), weights)           # (init_time, lead_day, region)
        point[m] = continuous_from_sums(s, "init_time")["rmse"].mean("lead_day")
        boot[m] = continuous_from_sums(resample_sums(s, idx))["rmse"].mean("lead_day")   # (boot, region)
    families = sorted(set(fam.values()))
    fp = {f: sum(point[m] for m in methods if fam[m] == f) / sum(fam[m] == f for m in methods) for f in families}
    fb = {f: sum(boot[m] for m in methods if fam[m] == f) / sum(fam[m] == f for m in methods) for f in families}
    nseed = {f: sum(fam[m] == f for m in methods) for f in families}

    rows = []
    for A, B in PAIRS[a.variable]:
        if A not in fp or B not in fp:
            print(f"skipped {A} vs {B}: not among the prediction files")
            continue
        d = fb[A] - fb[B]
        lo, hi = d.quantile(0.025, "boot"), d.quantile(0.975, "boot")
        for r in fp[A]["region"].values:
            est = float(fp[A].sel(region=r) - fp[B].sel(region=r))
            l_, h_ = float(lo.sel(region=r)), float(hi.sel(region=r))
            rows.append({"A": A, "B": B, "seeds_A": nseed[A], "seeds_B": nseed[B], "region": r,
                         "rmse_A": float(fp[A].sel(region=r)), "rmse_B": float(fp[B].sel(region=r)),
                         "A_minus_B": est, "lo": l_, "hi": h_,
                         "verdict": "A better" if h_ < 0 else ("B better" if l_ > 0 else "no clear difference")})
    out = pd.DataFrame(rows)
    path = common.RESULTS / f"{a.variable}_{a.obs}_pairs.csv"
    out.to_csv(path, index=False)
    print(out[out.region == "pakistan"].drop(columns="region").round(3).to_string(index=False))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
