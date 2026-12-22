# Shared tools & correction model (P3)

Owner: P3 · branch `p3-model`

Shared code (masks, metrics, bootstrap) goes in `src/c4/` so P1 and P2 can
`import c4`. Model code goes here; figures and tables in `results/model/`.

## Shared code in `src/c4/`

| Module | What it gives you |
|---|---|
| `c4.paths` | Study box, periods, `$C4_DATA` folders (from the skeleton) |
| `c4.metrics` | All scores. An exact copy of P2's `rain/scripts/scorelib.py` (bias, MAE, RMSE, correlation; hit rate, false alarm rate/ratio, frequency bias, CSI, SEDI; FSS; 5-day moving-block bootstrap with paired draws) plus `area_weights` and `anomaly_correlation` |
| `c4.masks` | Pakistan mask and the four sub-regions; ERA5 elevation, land-sea mask, terrain roughness |

P2's own files are not changed; `c4.metrics` is a copy, so P1 and the model are scored with
exactly the same code as the rain results. If `scorelib.py` changes, copy it again
(`src/c4/tests/test_metrics.py` is P2's test pointed at the copy).

```python
from c4.masks import region_masks
from c4.metrics import area_weights, continuous_scores, contingency, categorical_scores

masks = region_masks(ds["lat"], ds["lon"])     # "pakistan", "indus_plains", "coastal_sindh",
                                                # "balochistan", "northern_mountains"
w = area_weights(ds["lat"], masks["indus_plains"])
s = continuous_scores(ds["t2m_aifs"], ds["t2m_era5"], dims=("init_time", "lat", "lon"), weights=w)
```

`region_masks` takes and returns the same things as `region_masks` in
`rain/scripts/rainverify.py`, and builds the "pakistan" mask the same way, so the latitude
bands there can be swapped for these sub-regions with a one-line import change (P2's call).

## Sub-regions

A grid point belongs where its centre falls; the four are mutually exclusive and cover the
whole Pakistan mask (on the 0.25° grid: plains 523, coastal Sindh 75, Balochistan 509,
northern mountains 199 points without elevation).

- **Indus plains:** Punjab, Islamabad, Sindh north of 25.5° N, Khyber Pakhtunkhwa (incl. former FATA) below 1000 m
- **Coastal Sindh:** Sindh south of 25.5° N
- **Balochistan:** Balochistan province
- **Northern mountains:** Gilgit-Baltistan, Azad Kashmir, Khyber Pakhtunkhwa at or above 1000 m

Until the elevation file exists, Khyber Pakhtunkhwa is split at 34.5° N instead.
Borders: Natural Earth 1:50m country (via regionmask), 1:10m provinces (in `src/c4/data/`).

## One-time setup: elevation file

Run `model/setup_static_colab.ipynb` once (Colab or laptop). It writes
`$C4_DATA/shared/era5_static_pakistan.nc` (ERA5 orography and land-sea mask, not in git);
`c4.masks` then uses it automatically.

## Tests

```
pytest src/c4/tests
```
The first run downloads the Natural Earth border through regionmask (cached afterwards).
