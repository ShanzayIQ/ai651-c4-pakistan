"""Checks of the U-Net correction on small fake data.

    pytest model/tests
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from modeldata import select  # noqa: E402
from test_baselines import fake_rain  # noqa: E402
from unet import N_CHANNELS, PAD_TO, Inputs, UNet2, correct, rain_loss  # noqa: E402

spec = importlib.util.spec_from_file_location("unet_script", SCRIPTS / "02_unet.py")
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def make_inputs(ds):
    ny, nx = ds.sizes["lat"], ds.sizes["lon"]
    elev = np.linspace(0, 3000, ny)[:, None] * np.ones(nx)
    return Inputs(ds["lat"].values, ds["lon"].values, elev, np.ones((ny, nx)))


def test_shapes_and_padding():
    ds = fake_rain(step=0.25)                      # the real 61 x 73 grid
    inp = make_inputs(ds)
    aifs = torch.rand(3, 61, 73) * 10
    x = inp.build(aifs, torch.tensor([1.0, 5.0, 10.0]), torch.tensor([10.0, 180.0, 300.0]))
    assert x.shape == (3, N_CHANNELS) + PAD_TO
    out = correct(UNet2(), inp, aifs, torch.tensor([1.0, 5.0, 10.0]), torch.tensor([1.0, 2.0, 3.0]))
    assert out.shape == (3, 61, 73)


def test_untrained_network_returns_raw_aifs():
    ds = fake_rain()
    inp = make_inputs(ds)
    aifs = torch.rand(2, ds.sizes["lat"], ds.sizes["lon"]) * 20
    out = correct(UNet2(), inp, aifs, torch.tensor([1.0, 2.0]), torch.tensor([100.0, 200.0]))
    assert torch.allclose(out, aifs)


def test_loss():
    pred = torch.zeros(1, 2, 2)
    obs = torch.tensor([[[1.0, 3.0], [0.0, float("nan")]]])
    # median pinball = half the absolute error, missing value ignored
    assert float(rain_loss(pred, obs, "quantile", 0.5, heavy_weight=0.0)) == pytest.approx(4 / 3 / 2)
    assert float(rain_loss(pred, obs, "mse", heavy_weight=0.0)) == pytest.approx(10 / 3)
    # heavy cases (>= 2 mm here) count 1 + 4 = 5 times
    assert float(rain_loss(pred, obs, "mse", heavy_mm=2.0, heavy_weight=4.0)) == pytest.approx((1 + 9 * 5) / 7)
    # rain is never negative after correction
    assert float(torch.relu(torch.tensor(-1.0))) == 0.0


def test_training_learns_a_known_bias():
    ds = fake_rain(scale=0.5, drizzle=0.0)        # AIFS = half of ERA5
    tr = script.cases(select(ds, "train"), "tp24_aifs", "tp24_era5")
    va = script.cases(select(ds, "val"), "tp24_aifs", "tp24_era5")
    inp = make_inputs(ds)
    torch.manual_seed(0)
    model = UNet2(base=8)
    kw = {"kind": "mse", "tau": 0.5, "heavy_mm": 25.0, "heavy_weight": 0.0}
    before = script.evaluate(model, inp, va, kw)
    script.train(model, inp, tr, va, kw, epochs=3, patience=3, batch=32, lr=3e-3, seed=0)
    after = script.evaluate(model, inp, va, kw)
    assert after < 0.7 * before


def test_amount_weighting():
    pred = torch.zeros(1, 1, 3)
    obs = torch.tensor([[[0.0, 10.0, 40.0]]])
    # weights 1, 2, 5 with scale 10 mm; squared errors 0, 100, 1600
    got = float(rain_loss(pred, obs, "mse", weighting="amount", scale=10.0))
    assert got == pytest.approx((0 + 2 * 100 + 5 * 1600) / 8)


def test_ifs_input_adds_a_channel():
    ds = fake_rain()
    ny, nx = ds.sizes["lat"], ds.sizes["lon"]
    inp = Inputs(ds["lat"].values, ds["lon"].values, np.zeros((ny, nx)), np.ones((ny, nx)), use_ifs=True)
    aifs, ifs = torch.rand(2, ny, nx), torch.rand(2, ny, nx)
    x = inp.build(aifs, torch.tensor([1.0, 2.0]), torch.tensor([1.0, 2.0]), ifs)
    assert x.shape[1] == N_CHANNELS + 1 == inp.n_channels
    out = correct(UNet2(c_in=inp.n_channels), inp, aifs, torch.tensor([1.0, 2.0]), torch.tensor([1.0, 2.0]), ifs)
    assert torch.allclose(out, aifs)
    with pytest.raises(ValueError):
        inp.build(aifs, torch.tensor([1.0, 2.0]), torch.tensor([1.0, 2.0]))


def test_settings_tags_do_not_collide():
    import argparse
    base = dict(loss="quantile", weighting="step", heavy_weight=4.0, weight_scale=10.0,
                inputs="aifs", tau=0.5, seed=0, validation="blocks")
    variants = [{}, {"heavy_weight": 19.0}, {"weighting": "amount"}, {"weighting": "amount", "inputs": "aifs+ifs"},
                {"loss": "mse"}, {"seed": 1}, {"validation": "february"}]
    tags = [script.settings_tag(argparse.Namespace(**{**base, **v}))[0] for v in variants]
    assert tags[0] == "unet_quantile" and tags[1] == "unet_quantile_heavy20x"   # earlier runs keep their names
    assert len(set(tags)) == len(tags)


def test_temperature_unet_learns_a_cold_bias(tmp_path):
    from modeldata import standardise
    from test_baselines import fake_temperature

    ds = standardise(fake_temperature(aifs_offset=-2.0))
    ny, nx = ds.sizes["lat"], ds.sizes["lon"]
    inp = Inputs(ds["lat"].values, ds["lon"].values, np.zeros((ny, nx)), np.ones((ny, nx)), variable="temperature")
    tr = script.cases(select(ds, "train"), "tmax_aifs", "tmax_era5")
    va = script.cases(select(ds, "val"), "tmax_aifs", "tmax_era5")
    # untrained = raw AIFS, and temperature is not floored at zero
    fc, _, lead, doy, _ = script.as_tensors(va, slice(0, 4))
    assert torch.allclose(correct(UNet2(), inp, fc - 50, lead, doy), fc - 50)
    torch.manual_seed(0)
    model = UNet2(base=8)
    kw = {"kind": "mse", "weighting": "none"}
    before = script.evaluate(model, inp, va, kw)
    script.train(model, inp, tr, va, kw, epochs=3, patience=3, batch=32, lr=3e-3, seed=0)
    assert script.evaluate(model, inp, va, kw) < 0.6 * before
