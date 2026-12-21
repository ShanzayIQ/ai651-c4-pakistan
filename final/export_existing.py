"""Write test-split predictions of the EXISTING methods so compare.py can score everything alike.

    python final/export_existing.py --variable rain
    python final/export_existing.py --variable temperature

No retraining. Uses the existing code read-only:
  raw AIFS and IFS                                   from the aligned file
  baselines (model/scripts/baselines.py)             refitted exactly as 01_baselines.py does
                                                     (deterministic: same fit, same numbers)
  U-Net (model/scripts/unet.py)                      the SAVED weights in $C4_DATA/processed/model/,
                                                     every setting listed in results/model/
                                                     unet_runs.csv / temp_unet_runs.csv
U-Net predictions are made on the CPU, as the weights were trained there.
Writes $C4_DATA/processed/final/<variable>/<tag>.nc
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

import pandas as pd  # noqa: E402
import torch  # noqa: E402

# settings added to 02_unet.py over time; older weight files may not store them
ARG_DEFAULTS = {"variable": "rain", "loss": "quantile", "tau": 0.5, "weighting": "step", "heavy_mm": 25.0,
                "heavy_weight": 4.0, "weight_scale": 10.0, "inputs": "aifs", "seed": 0,
                "validation": "blocks", "base": 16}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--variable", choices=["rain", "temperature"], default="rain")
    p.add_argument("--skip-baselines", action="store_true")
    p.add_argument("--skip-unet", action="store_true")
    a = p.parse_args(argv)
    rain = a.variable == "rain"
    pre = "" if rain else "temp_"

    U = common.load_script("02_unet")
    import modeldata as md
    from baselines import AdditiveBias, LinearScaling, QuantileMapping
    from unet import Inputs, UNet2

    v = md.VARS[a.variable]
    ds = md.load_aligned(a.variable)
    train, test = md.select(ds, "train"), md.select(ds, "test")
    print(f"{a.variable}: train {train.sizes['init_time']} start dates, test {test.sizes['init_time']}")
    src = f"final/export_existing.py git {common.git_sha()}"
    save = lambda da, tag, method: print("  ->", common.save_pred(da, a.variable, tag, method, src).name)  # noqa: E731

    save(test[v["aifs"]], f"{pre}aifs", "AIFS")
    save(test[v["ifs"]], f"{pre}ifs", "IFS")

    if not a.skip_baselines:
        print("baselines (fitted on Mar 2025 - Jan 2026, as in 01_baselines.py) ...")
        if rain:
            save(LinearScaling().fit(train, v["aifs"], v["era5"]).apply(test, v["aifs"]),
                 "linear_scaling", "AIFS + linear scaling")
            save(QuantileMapping().fit(train, v["aifs"], v["era5"]).apply(test, v["aifs"]),
                 "quantile_mapping", "AIFS + quantile mapping")
            save(QuantileMapping(by_season=True, lead_window=1).fit(train, v["aifs"], v["era5"]).apply(test, v["aifs"]),
                 "seasonal_qm", "AIFS + seasonal QM")
        else:
            save(AdditiveBias().fit(train, v["aifs"], v["era5"]).apply(test, v["aifs"]),
                 "temp_bias_correction", "AIFS + bias correction")
            save(QuantileMapping(bounded=False).fit(train, v["aifs"], v["era5"]).apply(test, v["aifs"]),
                 "temp_quantile_mapping", "AIFS + quantile mapping")

    if a.skip_unet:
        return
    runs_csv = common.REPO / "results" / "model" / ("unet_runs.csv" if rain else "temp_unet_runs.csv")
    tags = pd.read_csv(runs_csv).query("obs == 'era5'")["tag"].drop_duplicates().tolist()
    elev, lsm = U.load_static(ds)
    missing = []
    for tag in tags:
        wfile = common.processed_dir("model") / (f"{tag}_rain.pt" if rain else f"{tag}.pt")
        if not wfile.exists():
            missing.append(wfile.name)
            continue
        saved = torch.load(wfile, map_location="cpu", weights_only=False)
        args = {**ARG_DEFAULTS, **saved["args"]}
        tag2, label = U.settings_tag(argparse.Namespace(**args))
        if tag2 != tag:
            print(f"  WARNING: {wfile.name} settings give tag {tag2}, expected {tag}")
        extra = v["ifs"] if args["inputs"] == "aifs+ifs" else None
        inputs = Inputs(ds["lat"].values, ds["lon"].values, elev, lsm, use_ifs=extra is not None, variable=a.variable)
        model = UNet2(c_in=inputs.n_channels, base=args["base"])
        model.load_state_dict(saved["state"])
        te = U.cases(test, v["aifs"], v["era5"], extra)
        pred = U.predict(model, inputs, test, te, v["aifs"])
        save(pred, tag, f"AIFS + U-Net ({label})")
    if missing:
        print(f"\nMISSING U-Net weights in {common.processed_dir('model')}: {missing}")


if __name__ == "__main__":
    main()
