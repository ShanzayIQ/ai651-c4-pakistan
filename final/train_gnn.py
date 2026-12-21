"""O4: train the grid GNN correction of AIFS (rain or daily max temperature), save predictions.

    python final/train_gnn.py --variable temperature                      # MSE, AIFS input
    python final/train_gnn.py --variable temperature --inputs aifs+ifs    # + IFS input
    python final/train_gnn.py --variable rain                             # pinball tau 0.5, amount weighting
    python final/train_gnn.py --variable rain --loss mse --weighting none # smoothing comparison
    python final/train_gnn.py --variable rain --head quantile             # distributional (8 quantiles)
    python final/train_gnn.py ... --seed 1                                # more seeds
    python final/train_gnn.py ... --epochs 1 --limit 64                   # smoke test (seconds)
    python final/train_gnn.py --arch unet --variable rain --head quantile # U-Net, same 8-quantile head

Everything that is not the network is taken from the U-Net pipeline unchanged, so the two are
compared fairly: the aligned files and splits (model/scripts/modeldata.py: training Mar 2025 -
Feb 2026 minus five 14-day validation blocks, test Mar - Sep 2026), the input channels
(unet.Inputs), the residual target, the loss (unet.rain_loss: pinball or squared error,
weighted by the observed amount), AdamW lr 1e-3, batch 16, up to 40 epochs, early stopping
after 8, the epoch with the lowest validation loss kept, and the validation scorecard
(02_unet.validation_scores). Like the U-Net, the loss covers the whole box, and the scores
cover Pakistan only.

Writes
  $C4_DATA/processed/final/<variable>/<tag>.nc          test predictions (scored by compare.py)
  $C4_DATA/processed/final/<variable>/<tag>_quantiles.nc  (quantile head) all test quantiles
  $C4_DATA/processed/final/weights/<tag>.pt             weights + settings + run info
  results/final/training/<tag>_training.csv, <tag>_validation.csv
  results/final/gnn_runs.csv                            one row per run
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402  (sets up sys.path for model/scripts and src)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import xarray as xr  # noqa: E402

from gnn import GridGNN, corrected, n_parameters, quantile_loss  # noqa: E402
from graph import build_graph  # noqa: E402
from hgnn import HierGNN  # noqa: E402
from hgraph import build_hgraph  # noqa: E402
from unetq import UNetQ  # noqa: E402

DEFAULT_TAUS = "0.05,0.1,0.25,0.5,0.75,0.9,0.95,0.99"


def settings_tag(a) -> tuple[str, str]:
    prefix = "temp_" if a.variable == "temperature" else ""
    arch = getattr(a, "arch", "flat")
    net = {"hier": "hgnn", "unet": "unet"}.get(arch, "gnn")
    if a.head == "quantile":
        tag, label = f"{prefix}{net}_mq", ["multi-quantile"]
    else:
        tag, label = f"{prefix}{net}_{a.loss}", [a.loss]
    if a.weighting == "amount":
        tag += f"_amount{a.weight_scale:g}mm"
        label.append(f"amount/{a.weight_scale:g}mm")
    elif a.weighting == "step":
        tag += f"_heavy{1 + a.heavy_weight:g}x"
        label.append(f"heavy x{1 + a.heavy_weight:g}")
    if a.inputs == "aifs+ifs":
        tag += "_ifs"
        label.append("+IFS input")
    if a.head == "point" and a.loss == "quantile" and a.tau != 0.5:
        tag += f"_tau{a.tau:g}"
        label.append(f"tau {a.tau:g}")
    flags = [] if net == "unet" else [(a.k, 8, "k"), (a.hidden, 64, "h")]
    if net == "unet":
        flags.append((a.base, 16, "b"))
    elif net == "gnn":
        flags.append((a.layers, 3, "L"))
    else:
        flags += [(a.mesh_deg, 1.0, "mesh"), (a.proc_layers, 4, "P"), (a.local_layers, 1, "loc"), (a.k_enc, 24, "kenc")]
    for flag, default, short in flags:
        if flag != default:
            tag += f"_{short}{flag:g}" if isinstance(flag, float) else f"_{short}{flag}"
            label.append(f"{short}={flag:g}" if isinstance(flag, float) else f"{short}={flag}")
    if a.limit:
        tag += f"_SMOKE{a.limit}"
        label.append("SMOKE TEST")
    if a.seed != 0:
        tag += f"_seed{a.seed}"
        label.append(f"seed {a.seed}")
    return tag, ", ".join(label)


def to_device(c: dict, device) -> dict:
    keys = ["fc", "obs", "lead", "doy"] + (["extra"] if "extra" in c else [])
    return {k: torch.from_numpy(np.ascontiguousarray(c[k])).to(device) for k in keys}


def batch(t: dict, idx):
    return t["fc"][idx], t["obs"][idx], t["lead"][idx], t["doy"][idx], (t["extra"][idx] if "extra" in t else None)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--variable", choices=["rain", "temperature"], default="rain")
    p.add_argument("--head", choices=["point", "quantile"], default="point")
    p.add_argument("--loss", choices=["quantile", "mse"], default=None,
                   help="point head only; default: quantile (pinball) for rain, mse for temperature")
    p.add_argument("--tau", type=float, default=0.5)
    p.add_argument("--taus", default=DEFAULT_TAUS, help="quantile head: levels, comma separated")
    p.add_argument("--weighting", choices=["step", "amount", "none"], default=None,
                   help="default: amount for rain (the U-Net setting chosen on validation), none for temperature")
    p.add_argument("--weight-scale", type=float, default=10.0)
    p.add_argument("--heavy-mm", type=float, default=25.0)
    p.add_argument("--heavy-weight", type=float, default=4.0)
    p.add_argument("--inputs", choices=["aifs", "aifs+ifs"], default="aifs")
    p.add_argument("--k", type=int, default=8, help="neighbours per node")
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--layers", type=int, default=3, help="flat GNN: message-passing layers")
    p.add_argument("--arch", choices=["flat", "hier", "unet"], default="flat",
                   help="flat: k-NN grid graph (the proposal's design); hier: two-level grid -> 1 deg mesh -> grid; "
                        "unet: the mid-project U-Net architecture (quantile head only)")
    p.add_argument("--base", type=int, default=16, help="unet: base channels (16 as in the mid-project U-Net)")
    p.add_argument("--mesh-deg", type=float, default=1.0, help="hier: mesh spacing in degrees")
    p.add_argument("--proc-layers", type=int, default=4, help="hier: message-passing layers on the mesh")
    p.add_argument("--local-layers", type=int, default=1, help="hier: final layers on the grid graph")
    p.add_argument("--k-enc", type=int, default=24, help="hier: grid points sending to each mesh node")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto", help="auto, cuda, cuda:1, cpu")
    p.add_argument("--limit", type=int, default=0, help="smoke test: use only this many training cases")
    a = p.parse_args(argv)
    rain = a.variable == "rain"
    if a.head == "quantile" and not rain:
        raise SystemExit("the quantile head is for rain only")
    if a.arch == "unet" and a.head != "quantile":
        raise SystemExit("--arch unet is for the quantile head only: point U-Nets are the saved mid-project runs "
                         "(export_existing.py), and retraining one here would overwrite their predictions")
    a.loss = a.loss or ("quantile" if rain else "mse")
    a.weighting = a.weighting or ("amount" if rain else "none")

    common.set_determinism(a.seed)
    device = common.pick_device(a.device)
    U = common.load_script("02_unet")          # existing U-Net script, used read-only
    import modeldata as md
    from unet import Inputs, rain_loss

    tag, label = settings_tag(a)
    method = f"AIFS + {({'hier': 'two-level GNN', 'unet': 'U-Net'}).get(a.arch, 'GNN')} ({label})"
    out = common.RESULTS
    (out / "training").mkdir(parents=True, exist_ok=True)
    wdir = common.processed_dir("final", "weights")
    print(f"run {tag} on {device}")

    v = md.VARS[a.variable]
    extra = v["ifs"] if a.inputs == "aifs+ifs" else None
    ds = md.load_aligned(a.variable)
    elev, lsm = U.load_static(ds)
    base_train = md.select(ds, "train")
    train_ds, val_ds, test_ds = md.select_blocked(ds, "train"), md.select_blocked(ds, "val"), md.select(ds, "test")
    tr, va, te = (U.cases(s, v["aifs"], v["era5"], extra) for s in (train_ds, val_ds, test_ds))
    if a.limit:
        tr = {k: x[: a.limit] for k, x in tr.items()}
    print(f"  cases: train {len(tr['fc'])}, validation {len(va['fc'])}, test {len(te['fc'])}")

    inputs = Inputs(ds["lat"].values, ds["lon"].values, elev, lsm, use_ifs=extra is not None, variable=a.variable)
    inputs.static = inputs.static.to(device)
    shape = f"{ds.sizes['lat']}x{ds.sizes['lon']}"
    if a.arch == "unet":
        g = {}
    elif a.arch == "flat":
        cache = common.processed_dir("final") / f"graph_k{a.k}_{shape}.npz"
        g = build_graph(ds["lat"].values, ds["lon"].values, elev, lsm, k=a.k, cache=cache)
        g = {"nbr": g["nbr"], "edge": g["edge"]}
    else:
        cache = common.processed_dir("final") / f"hgraph_mesh{a.mesh_deg:g}_kenc{a.k_enc}_k{a.k}_{shape}.npz"
        g = build_hgraph(ds["lat"].values, ds["lon"].values, elev, lsm, mesh_deg=a.mesh_deg, k_enc=a.k_enc,
                         k_local=a.k, cache=cache)
        g = {k_: x for k_, x in g.items() if k_ != "mesh_shape"}
    gt = {k_: torch.from_numpy(np.ascontiguousarray(x)).to(device) for k_, x in g.items()}

    tl = [round(float(t), 6) for t in a.taus.split(",")] if a.head == "quantile" else []
    taus = torch.tensor(tl, device=device) if tl else None
    if taus is not None and not torch.all(taus[1:] > taus[:-1]):
        raise SystemExit("--taus must be increasing")
    n_out = 1 if taus is None else len(taus)
    if a.arch == "unet":
        model = UNetQ(c_in=inputs.n_channels, ny=ds.sizes["lat"], nx=ds.sizes["lon"], base=a.base,
                      n_out=n_out).to(device)
        print(f"  U-Net: {n_parameters(model):,} parameters, {inputs.n_channels} input channels, base {a.base}, "
              f"{n_out} output maps")
    elif a.arch == "flat":
        model = GridGNN(c_in=inputs.n_channels, e_in=g["edge"].shape[-1], hidden=a.hidden, layers=a.layers,
                        n_out=n_out).to(device)
        print(f"  GNN: {n_parameters(model):,} parameters, {inputs.n_channels} node inputs, k={a.k}, "
              f"{g['nbr'].size:,} edges")
    else:
        model = HierGNN(c_in=inputs.n_channels, e_in=g["edge"].shape[-1], hidden=a.hidden,
                        proc_layers=a.proc_layers, local_layers=a.local_layers, n_out=n_out).to(device)
        print(f"  two-level GNN: {n_parameters(model):,} parameters, {g['mesh_static'].shape[0]} mesh nodes "
              f"({a.mesh_deg:g} deg), {a.proc_layers} mesh layers, {a.local_layers} grid layer(s), "
              f"edges: enc {g['enc_nbr'].size:,}, mesh {g['mesh_nbr'].size:,}, dec {g['dec_nbr'].size:,}, "
              f"grid {g['nbr'].size:,}")

    loss_kw = {"kind": a.loss, "tau": a.tau, "heavy_mm": a.heavy_mm, "heavy_weight": a.heavy_weight,
               "weighting": a.weighting, "scale": a.weight_scale}

    def loss_of(pred, obs):
        if taus is None:
            return rain_loss(pred, obs, **loss_kw)
        return quantile_loss(pred, obs, taus, weighting=a.weighting, scale=a.weight_scale)

    T = {name: to_device(c, device) for name, c in (("tr", tr), ("va", va), ("te", te))}

    def evaluate(t: dict, bs: int = 32) -> float:
        model.eval()
        total, n = 0.0, 0
        with torch.no_grad():
            for s in range(0, len(t["fc"]), bs):
                fc, obs, lead, doy, ifs = batch(t, slice(s, s + bs))
                total += float(loss_of(corrected(model, inputs, gt, fc, lead, doy, ifs), obs)) * len(fc)
                n += len(fc)
        return total / max(n, 1)

    print(f"  validation loss of raw AIFS (untrained network): {evaluate(T['va']):.4f}")
    gen = torch.Generator().manual_seed(a.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    best, best_state, bad, log = np.inf, None, 0, []
    t_start = time.time()
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        model.train()
        order = torch.randperm(len(T["tr"]["fc"]), generator=gen).to(device)
        running, n = 0.0, 0
        for s in range(0, len(order), a.batch):
            fc, obs, lead, doy, ifs = batch(T["tr"], order[s:s + a.batch])
            loss = loss_of(corrected(model, inputs, gt, fc, lead, doy, ifs), obs)
            opt.zero_grad()
            loss.backward()
            opt.step()
            running += loss.item() * len(fc)
            n += len(fc)
        val = evaluate(T["va"])
        log.append({"epoch": ep, "train_loss": running / n, "val_loss": val, "seconds": time.time() - t0})
        mark = ""
        if val < best - 1e-6:
            best, bad, mark = val, 0, "  (best so far)"
            best_state = {k: x.detach().clone() for k, x in model.state_dict().items()}
        else:
            bad += 1
        print(f"  epoch {ep:2d}  train {running / n:.4f}  val {val:.4f}  {time.time() - t0:.0f} s{mark}", flush=True)
        if bad >= a.patience:
            print(f"  stopping: no improvement on validation for {a.patience} epochs")
            break
    model.load_state_dict(best_state)
    log = pd.DataFrame(log)
    log.to_csv(out / "training" / f"{tag}_training.csv", index=False)
    best_epoch = int(log["val_loss"].idxmin()) + 1
    info = common.run_info(vars(a), device)
    info.update({"tag": tag, "method": method, "best_epoch": best_epoch, "epochs_run": len(log),
                 "train_minutes": (time.time() - t_start) / 60, "n_parameters": n_parameters(model)})
    torch.save({"state": model.state_dict(), "info": info}, wdir / f"{tag}.pt")

    # --- predictions on validation and test cases
    def predict(sub: xr.Dataset, t: dict, c: dict, bs: int = 32) -> np.ndarray:
        model.eval()
        shape = sub[v["aifs"]].transpose("init_time", "lead_day", "lat", "lon").shape
        q = 1 if taus is None else len(taus)
        arr = np.full(shape[:2] + ((q,) if taus is not None else ()) + shape[2:], np.nan, "float32")
        with torch.no_grad():
            for s in range(0, len(t["fc"]), bs):
                sl = slice(s, s + bs)
                fc, _, lead, doy, ifs = batch(t, sl)
                arr[c["i"][sl], c["l"][sl]] = corrected(model, inputs, gt, fc, lead, doy, ifs).cpu().numpy()
        return arr

    def as_da(sub: xr.Dataset, arr: np.ndarray) -> xr.DataArray:
        da = sub[v["aifs"]].transpose("init_time", "lead_day", "lat", "lon")
        return da.copy(data=arr).where(sub[v["aifs"]].notnull())

    events = U.events_for(a.variable, base_train, v["era5"])
    pak_val = U.region_weights(val_ds).sel(region="pakistan", drop=True)
    pv, pt = predict(val_ds, T["va"], va), predict(test_ds, T["te"], te)
    src = f"final/train_gnn.py git {info['git']}"

    if taus is None:
        val_methods = {"AIFS": val_ds[v["aifs"]], method: as_da(val_ds, pv)}
        common.save_pred(as_da(test_ds, pt), a.variable, tag, method, src, {"info": info})
    else:
        val_methods = {"AIFS": val_ds[v["aifs"]]}
        for m, tau in enumerate(tl):
            val_methods[f"{method}, q{tau:g}"] = as_da(val_ds, pv[:, :, m])
    val = U.validation_scores(val_methods, val_ds[v["era5"]], pak_val, events)

    chosen = None
    if taus is not None:
        # median = the point forecast; plus the quantile whose 50 mm frequency bias on
        # VALIDATION is closest to 1 (chosen before the test set is looked at)
        im = tl.index(0.5) if 0.5 in tl else len(tl) // 2
        qrows = val[val.method.str.contains(", q")].copy()
        qrows["dist"] = np.abs(np.log(qrows["freq_bias_50"].clip(lower=1e-6)))
        best_row = qrows.loc[qrows["dist"].idxmin()]
        chosen = round(float(best_row["method"].rsplit("q", 1)[1]), 6)
        ic = tl.index(chosen)
        print(f"  quantile with 50 mm frequency bias closest to 1 on validation: {chosen:g} "
              f"(FB50 {best_row['freq_bias_50']:.2f})")
        common.save_pred(as_da(test_ds, pt[:, :, im]), a.variable, tag, f"{method}, median", src, {"info": info})
        common.save_pred(as_da(test_ds, pt[:, :, ic]), a.variable, f"{tag}_qsel", f"{method}, q{chosen:g} (chosen on val)",
                         src, {"info": info})
        da = test_ds[v["aifs"]].transpose("init_time", "lead_day", "lat", "lon")
        qda = xr.DataArray(pt, dims=("init_time", "lead_day", "quantile", "lat", "lon"),
                           coords={"init_time": da["init_time"], "lead_day": da["lead_day"], "quantile": tl,
                                   "lat": da["lat"], "lon": da["lon"]}, name="quantiles")
        qda.attrs = {"method": method, "tag": tag, "info": json.dumps(info)}
        qda.to_netcdf(common.pred_dir(a.variable) / f"{tag}_quantiles.nc",
                      encoding={"quantiles": {"zlib": True, "complevel": 4}})

    val.to_csv(out / "training" / f"{tag}_validation.csv", index=False)
    print("\nVALIDATION, Pakistan, all validation cases pooled, vs ERA5:")
    print(val.set_index("method").round(3).to_string())

    row = {"tag": tag, "arch": a.arch, "variable": a.variable, "head": a.head, "loss": a.loss if taus is None else "multi-pinball",
           "weighting": a.weighting, "inputs": a.inputs, "k": a.k, "hidden": a.hidden, "layers": a.layers,
           "seed": a.seed, "chosen_quantile": chosen, "best_epoch": best_epoch, "epochs_run": len(log),
           "n_parameters": n_parameters(model), "train_minutes": round(info["train_minutes"], 2),
           "device": str(device), "git": info["git"]}
    pick = val.set_index("method")
    main_row = method if taus is None else f"{method}, q{(tl[im]):g}"
    for k_, x in pick.loc[main_row].items():
        row[f"val_{k_}"] = x
    for k_, x in pick.loc["AIFS"].items():
        row[f"val_aifs_{k_}"] = x
    runs = out / "gnn_runs.csv"
    old = pd.read_csv(runs) if runs.exists() else pd.DataFrame()
    if len(old):
        old = old[old["tag"] != tag]
    pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(runs, index=False)
    print(f"\nsaved predictions for {tag} in {common.pred_dir(a.variable)}; run row in {runs}")


if __name__ == "__main__":
    main()
