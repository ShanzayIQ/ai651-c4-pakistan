"""O4 step 2: train the U-Net correction of AIFS rain or temperature and score it on the test split.

    python model/scripts/02_unet.py                          # quantile loss, x5 step weighting
    python model/scripts/02_unet.py --weighting amount       # weight grows with the rain amount
    python model/scripts/02_unet.py --inputs aifs+ifs        # IFS rain as a second input
    python model/scripts/02_unet.py --loss mse               # squared error, for comparison
    python model/scripts/02_unet.py --load                   # rescore saved weights, no training
    python model/scripts/02_unet.py --epochs 3               # quick trial run
    python model/scripts/02_unet.py --variable temperature   # daily maximum temperature:
                                                             # squared error, no weighting

Trains on Mar 2025 - Feb 2026 minus five 14-day validation blocks spread over the year
(see modeldata.select_blocked; --validation february gives the original Feb-only split),
keeps the epoch with the lowest validation loss, then scores the corrected forecasts:

  on VALIDATION (choose between settings with these): RMSE, bias, and frequency bias,
  hit rate and SEDI at 25 and 50 mm, for raw AIFS and the U-Net, Pakistan grid points,
  pooled over all validation cases;
  on TEST (report only the setting chosen on validation): the same tables as
  01_baselines.py, beside raw AIFS, raw IFS, linear scaling and quantile mapping.

Needs $C4_DATA/shared/era5_static_pakistan.nc (model/setup_static_colab.ipynb).
Writes, with <tag> naming the settings (e.g. unet_quantile_amount10mm_ifs):
  results/model/<tag>_validation.csv, _summary.csv, _continuous.csv, _categorical.csv,
                <tag>_training.csv, fig_<tag>_lead.png
  results/model/unet_runs.csv          one row per setting: validation and test scores
                                       (temperature: temp_unet_runs.csv, tags start temp_)
  $C4_DATA/processed/model/<tag>_rain.pt   the trained weights (not in git)
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines import AdditiveBias, LinearScaling, QuantileMapping  # noqa: E402
from modeldata import UNITS, VARS, load_aligned, select, select_blocked, test_periods  # noqa: E402
from scoring import RESULTS, common_cases, events_for, figure, print_summary, region_weights, score  # noqa: E402
from unet import Inputs, UNet2, correct, n_parameters, rain_loss  # noqa: E402

from c4.masks import STATIC_FILE, _on_grid  # noqa: E402
from c4.metrics import categorical_scores, contingency, continuous_scores  # noqa: E402
from c4.paths import processed_dir, shared_dir  # noqa: E402



def label_str(label) -> str:
    return label if isinstance(label, str) else f"{label:g}"


# ----------------------------------------------------------------------------- data
def load_static(ds: xr.Dataset, path=None) -> tuple[np.ndarray, np.ndarray]:
    path = Path(path) if path else shared_dir() / STATIC_FILE
    if not path.exists():
        raise SystemExit(f"{path} not found: run model/setup_static_colab.ipynb first")
    with xr.open_dataset(path) as st:
        st = st.load()
    elev = _on_grid(st["elevation"], ds["lat"], ds["lon"]).values
    lsm = _on_grid(st["land_sea_mask"], ds["lat"], ds["lon"]).values
    return elev, lsm


def cases(sub: xr.Dataset, fc: str, obs: str, extra: str | None = None) -> dict[str, np.ndarray]:
    """Flatten (init_time, lead_day) into cases, keeping those with a target map.
    `extra` = a second forecast variable to carry along as an input (the IFS forecast)."""
    arr = lambda name: sub[name].transpose("init_time", "lead_day", "lat", "lon").values  # noqa: E731
    f, o = arr(fc), arr(obs)
    valid = sub["valid_date"].transpose("init_time", "lead_day").values
    ni, nl = f.shape[:2]
    ii, ll = np.meshgrid(np.arange(ni), np.arange(nl), indexing="ij")
    keep = (np.isfinite(o).any(axis=(2, 3)) & np.isfinite(f).any(axis=(2, 3))).ravel()
    ii, ll = ii.ravel()[keep], ll.ravel()[keep]
    doy = pd.DatetimeIndex(valid[ii, ll]).day_of_year.values
    c = {"fc": np.nan_to_num(f[ii, ll]).astype("float32"), "obs": o[ii, ll].astype("float32"),
         "lead": sub["lead_day"].values[ll].astype("float32"), "doy": doy.astype("float32"),
         "i": ii, "l": ll}
    if extra is not None:
        c["extra"] = np.nan_to_num(arr(extra)[ii, ll]).astype("float32")
    return c


def as_tensors(c: dict, idx) -> tuple:
    t = lambda k: torch.from_numpy(c[k][idx])  # noqa: E731
    return t("fc"), t("obs"), t("lead"), t("doy"), (t("extra") if "extra" in c else None)


# ----------------------------------------------------------------------------- training
def evaluate(model, inputs, c, loss_kw, batch=64) -> float:
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for s in range(0, len(c["fc"]), batch):
            fc, obs, lead, doy, ifs = as_tensors(c, slice(s, s + batch))
            loss = rain_loss(correct(model, inputs, fc, lead, doy, ifs), obs, **loss_kw)
            total += float(loss) * len(fc)
            n += len(fc)
    return total / max(n, 1)


def train(model, inputs, tr, va, loss_kw, epochs, patience, batch, lr, seed) -> pd.DataFrame:
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best, best_state, bad, log = np.inf, None, 0, []
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        order = torch.randperm(len(tr["fc"]), generator=g).numpy()
        running, n = 0.0, 0
        for s in range(0, len(order), batch):
            fc, obs, lead, doy, ifs = as_tensors(tr, order[s:s + batch])
            loss = rain_loss(correct(model, inputs, fc, lead, doy, ifs), obs, **loss_kw)
            opt.zero_grad()
            loss.backward()
            opt.step()
            running += loss.item() * len(fc)
            n += len(fc)
        val = evaluate(model, inputs, va, loss_kw)
        log.append({"epoch": ep, "train_loss": running / n, "val_loss": val, "seconds": time.time() - t0})
        mark = ""
        if val < best - 1e-6:
            best, bad, mark = val, 0, "  (best so far)"
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        print(f"  epoch {ep:2d}  train {running / n:.4f}  val {val:.4f}  {time.time() - t0:.0f} s{mark}")
        if bad >= patience:
            print(f"  stopping: no improvement on validation for {patience} epochs")
            break
    model.load_state_dict(best_state)
    return pd.DataFrame(log)


def predict(model, inputs, sub: xr.Dataset, c: dict, fc_var: str, batch=64) -> xr.DataArray:
    model.eval()
    out = np.full(sub[fc_var].transpose("init_time", "lead_day", "lat", "lon").shape, np.nan, "float32")
    with torch.no_grad():
        for s in range(0, len(c["fc"]), batch):
            sl = slice(s, s + batch)
            fc, _, lead, doy, ifs = as_tensors(c, sl)
            out[c["i"][sl], c["l"][sl]] = correct(model, inputs, fc, lead, doy, ifs).numpy()
    da = sub[fc_var].transpose("init_time", "lead_day", "lat", "lon")
    return da.copy(data=out).where(sub[fc_var].notnull())


# ----------------------------------------------------------------------------- validation scores
def validation_scores(methods: dict[str, xr.DataArray], obs: xr.DataArray, weight: xr.DataArray,
                      events: dict) -> pd.DataFrame:
    """RMSE, bias and the headline event scores over Pakistan, pooled over all validation cases."""
    dims = ("init_time", "lead_day", "lat", "lon")
    rows = []
    for name, f in common_cases(methods, obs).items():
        o = obs.where(f.notnull())
        c = continuous_scores(f, o, dims, weight)
        row = {"method": name, "rmse": float(c["rmse"]), "bias": float(c["bias"])}
        for label in events["headline"]:
            e = categorical_scores(contingency(f, o, events["thresholds"][label], dims, weight))
            k = label_str(label)
            row.update({f"freq_bias_{k}": float(e["freq_bias"]), f"hit_rate_{k}": float(e["hit_rate"]),
                        f"sedi_{k}": float(e["sedi"])})
        rows.append(row)
    return pd.DataFrame(rows)


def record_run(path: Path, row: dict) -> None:
    """Add or replace this setting's row in results/model/unet_runs.csv."""
    runs = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if len(runs):
        runs = runs[~((runs["tag"] == row["tag"]) & (runs["obs"] == row["obs"]))]
    pd.concat([runs, pd.DataFrame([row])], ignore_index=True).to_csv(path, index=False)


# ----------------------------------------------------------------------------- main
def settings_tag(a) -> tuple[str, str]:
    """File tag and a short readable label for the method name."""
    prefix = "temp_" if getattr(a, "variable", "rain") == "temperature" else ""
    tag, label = f"{prefix}unet_{a.loss}", [a.loss]
    if a.weighting == "step":
        if a.heavy_weight != 4.0:
            tag += f"_heavy{1 + a.heavy_weight:g}x"
        label.append(f"heavy x{1 + a.heavy_weight:g}")
    elif a.weighting == "amount":
        tag += f"_amount{a.weight_scale:g}mm"
        label.append(f"amount/{a.weight_scale:g}mm")
    elif prefix == "":
        tag += "_unweighted"
        label.append("unweighted")
    if a.inputs == "aifs+ifs":
        tag += "_ifs"
        label.append("+IFS input")
    if a.tau != 0.5:
        tag += f"_tau{a.tau:g}"
        label.append(f"tau {a.tau:g}")
    if a.seed != 0:
        tag += f"_seed{a.seed}"
        label.append(f"seed {a.seed}")
    if a.validation == "february":
        tag += "_feb"
        label.append("Feb validation")
    return tag, ", ".join(label)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--variable", choices=["rain", "temperature"], default="rain")
    p.add_argument("--loss", choices=["quantile", "mse"], default=None,
                   help="default: quantile for rain, mse for temperature (as in the proposal)")
    p.add_argument("--tau", type=float, default=0.5, help="quantile for the quantile loss")
    p.add_argument("--weighting", choices=["step", "amount", "none"], default=None,
                   help="step: heavy-rain cases count (1 + heavy-weight) times; "
                        "amount: weight = 1 + rain / weight-scale; none: all cases equal. "
                        "Default: step for rain, none for temperature")
    p.add_argument("--heavy-mm", type=float, default=25.0)
    p.add_argument("--heavy-weight", type=float, default=4.0,
                   help="step weighting: 4 = heavy cases count 5x, 19 = 20x, 49 = 50x")
    p.add_argument("--weight-scale", type=float, default=10.0,
                   help="amount weighting: mm of rain per extra unit of weight")
    p.add_argument("--inputs", choices=["aifs", "aifs+ifs"], default="aifs")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--validation", choices=["blocks", "february"], default="blocks",
                   help="blocks: every fifth 14-day block of Mar 2025 - Feb 2026 (all seasons); "
                        "february: train Mar 2025 - Jan 2026, validate on Feb 2026 only")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--base", type=int, default=16, help="channels in the first U-Net level")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--skip-baselines", action="store_true", help="score only AIFS, IFS and the U-Net")
    p.add_argument("--load", action="store_true",
                   help="skip training: rescore the weights saved by an earlier run with the same settings")
    p.add_argument("--obs", choices=["era5", "imerg"], default="era5", help="observations to score against")
    p.add_argument("--compare-to", choices=["bias-correction", "linear-scaling", "quantile-mapping"], default=None,
                   help="also give the U-Net's RMSE change versus this baseline, with its 95%% interval "
                        "(bias-correction is temperature; linear-scaling is rain)")
    p.add_argument("--data", default=None)
    p.add_argument("--static", default=None)
    p.add_argument("--out", default=str(RESULTS))
    a = p.parse_args(argv)
    rain = a.variable == "rain"
    a.loss = a.loss or ("quantile" if rain else "mse")
    a.weighting = a.weighting or ("step" if rain else "none")
    if not rain and a.obs != "era5":
        raise SystemExit("temperature is scored against ERA5 only")
    reference = {"bias-correction": "AIFS + bias correction", "linear-scaling": "AIFS + linear scaling",
                 "quantile-mapping": "AIFS + quantile mapping"}.get(a.compare_to)
    if reference and a.skip_baselines:
        raise SystemExit("--compare-to needs the baselines: leave out --skip-baselines")
    if a.compare_to in (("bias-correction",) if rain else ("linear-scaling",)):
        raise SystemExit(f"{a.compare_to} is not a {a.variable} baseline")

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    tag, label = settings_tag(a)
    method = f"AIFS + U-Net ({label})"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    v = VARS[a.variable]
    extra = v["ifs"] if a.inputs == "aifs+ifs" else None

    print(f"run {tag}")
    print(f"loading aligned {a.variable} ...")
    ds = load_aligned(a.variable, a.data)
    elev, lsm = load_static(ds, a.static)
    # baselines are always fitted as in 01_baselines.py (Mar 2025 - Jan 2026), so their
    # scores here match that script exactly; only the U-Net uses the chosen validation
    base_train, test_ds = select(ds, "train"), select(ds, "test")
    pick = select_blocked if a.validation == "blocks" else select
    train_ds, val_ds = pick(ds, "train"), pick(ds, "val")
    tr, va, te = (cases(s, v["aifs"], v["era5"], extra) for s in (train_ds, val_ds, test_ds))
    events = events_for(a.variable, base_train, v["era5"])
    print(f"  validation: {a.validation}")
    print(f"  cases (start date x lead day): train {len(tr['fc'])}, validation {len(va['fc'])}, test {len(te['fc'])}")

    inputs = Inputs(ds["lat"].values, ds["lon"].values, elev, lsm, use_ifs=extra is not None, variable=a.variable)
    model = UNet2(c_in=inputs.n_channels, base=a.base)
    loss_kw = {"kind": a.loss, "tau": a.tau, "heavy_mm": a.heavy_mm, "heavy_weight": a.heavy_weight,
               "weighting": a.weighting, "scale": a.weight_scale}
    weights = processed_dir("model") / (f"{tag}_rain.pt" if rain else f"{tag}.pt")
    print(f"  validation loss of raw AIFS (untrained network): {evaluate(model, inputs, va, loss_kw):.4f}")
    best_epoch, epochs_run = None, None
    if a.load:
        saved = torch.load(weights, map_location="cpu")
        model = UNet2(c_in=inputs.n_channels, base=saved["args"]["base"])
        model.load_state_dict(saved["state"])
        print(f"loaded {weights}")
        log_path = out / f"{tag}_training.csv"
        if log_path.exists():
            log = pd.read_csv(log_path)
            best_epoch, epochs_run = int(log["val_loss"].idxmin()) + 1, len(log)
    else:
        print(f"training: {n_parameters(model):,} parameters, {inputs.n_channels} input channels, loss {loss_kw}")
        log = train(model, inputs, tr, va, loss_kw, a.epochs, a.patience, a.batch, a.lr, a.seed)
        log.to_csv(out / f"{tag}_training.csv", index=False)
        torch.save({"state": model.state_dict(), "args": vars(a)}, weights)
        best_epoch, epochs_run = int(log["val_loss"].idxmin()) + 1, len(log)
    print(f"  validation loss of the corrected forecasts: {evaluate(model, inputs, va, loss_kw):.4f}")

    # --- validation scorecard (use this to choose between settings)
    pak_val = region_weights(val_ds).sel(region="pakistan", drop=True)
    val_methods = {"AIFS": val_ds[v["aifs"]], method: predict(model, inputs, val_ds, va, v["aifs"])}
    val = validation_scores(val_methods, val_ds[v["era5"]], pak_val, events)
    val.to_csv(out / f"{tag}_validation.csv", index=False)
    print("\nVALIDATION (choose settings by these), Pakistan, all validation cases pooled, vs ERA5:")
    print(val.set_index("method").round(3).to_string())

    # --- test scores (report only for the setting chosen on validation)
    print("\nscoring on the test split ...")
    methods = {"AIFS": test_ds[v["aifs"]], "IFS": test_ds[v["ifs"]]}
    if not a.skip_baselines and rain:
        methods["AIFS + linear scaling"] = LinearScaling().fit(base_train, v["aifs"], v["era5"]).apply(test_ds, v["aifs"])
        methods["AIFS + quantile mapping"] = QuantileMapping().fit(base_train, v["aifs"], v["era5"]).apply(test_ds, v["aifs"])
    elif not a.skip_baselines:
        methods["AIFS + bias correction"] = AdditiveBias().fit(base_train, v["aifs"], v["era5"]).apply(test_ds, v["aifs"])
        methods["AIFS + quantile mapping"] = QuantileMapping(bounded=False).fit(
            base_train, v["aifs"], v["era5"]).apply(test_ds, v["aifs"])
    methods[method] = predict(model, inputs, test_ds, te, v["aifs"])
    obs_var = v[a.obs]
    methods = common_cases(methods, test_ds[obs_var])
    cont, cat, summary = score(methods, test_ds[obs_var].where(methods["AIFS"].notnull()),
                               region_weights(test_ds), test_periods(test_ds), events, reference)
    suffix = "" if a.obs == "era5" else f"_vs_{a.obs}"
    cont.to_csv(out / f"{tag}_continuous{suffix}.csv", index=False)
    cat.to_csv(out / f"{tag}_categorical{suffix}.csv", index=False)
    summary.to_csv(out / f"{tag}_summary{suffix}.csv", index=False)
    figure(cont, out / f"fig_{tag}_lead{suffix}.png", a.obs.upper(), UNITS[a.variable])
    print_summary(summary, cat, a.obs.upper(), events)
    if reference:
        cmpd = summary[(summary.region == "pakistan") & (summary.method == method)].set_index("period")
        print(f"\nU-Net minus {reference}, RMSE averaged over lead days 1-10, with its 95% interval")
        print("(negative = the U-Net is better; same bootstrap draws as above):")
        print(cmpd[["rmse_minus_ref", "rmse_minus_ref_lo", "rmse_minus_ref_hi"]].round(3).to_string())

    # --- one row per setting in unet_runs.csv
    u_val = val.set_index("method").loc[method]
    a_val = val.set_index("method").loc["AIFS"]
    s = summary[(summary.region == "pakistan") & (summary.period == "all")].set_index("method").loc[method]
    e = cat[(cat.region == "pakistan") & (cat.period == "all") & (cat.method == method)]
    e = e.groupby(events["col"])[["freq_bias", "sedi"]].mean()
    row = {"tag": tag, "variable": a.variable, "obs": a.obs, "loss": a.loss, "weighting": a.weighting,
           "heavy_weight": a.heavy_weight if a.weighting == "step" else None,
           "weight_scale": a.weight_scale if a.weighting == "amount" else None,
           "inputs": a.inputs, "tau": a.tau, "seed": a.seed, "validation": a.validation,
           "best_epoch": best_epoch, "epochs_run": epochs_run,
           **{f"val_{k}": u_val[k] for k in u_val.index},
           **{f"val_aifs_{k}": a_val[k] for k in a_val.index},
           "test_rmse": s["rmse"], "test_bias": s["bias"], "test_rmse_minus_aifs": s["rmse_minus_aifs"],
           "test_rmse_minus_aifs_lo": s["rmse_minus_aifs_lo"], "test_rmse_minus_aifs_hi": s["rmse_minus_aifs_hi"],
           **{f"test_freq_bias_{label_str(t)}": e.loc[t, "freq_bias"] for t in events["headline"]},
           **{f"test_sedi_{label_str(t)}": e.loc[t, "sedi"] for t in events["headline"]}}
    if reference:
        row.update({"test_reference": reference, "test_rmse_minus_ref": s["rmse_minus_ref"],
                    "test_rmse_minus_ref_lo": s["rmse_minus_ref_lo"], "test_rmse_minus_ref_hi": s["rmse_minus_ref_hi"]})
    runs_file = "unet_runs.csv" if rain else "temp_unet_runs.csv"
    record_run(out / runs_file, row)
    print(f"\nwrote {out} (and added {tag} to {runs_file})")


if __name__ == "__main__":
    main()
