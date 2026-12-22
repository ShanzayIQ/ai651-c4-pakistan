# Final experiments: grid GNN and one fair comparison of all corrections (O4)

New code only. Nothing in `model/`, `rain/`, `temperature/` or `src/` is changed; those files are imported read-only.

| File | What it does |
|---|---|
| `common.py` | Paths, seeds and deterministic settings, prediction files, the 1991–2020 thresholds |
| `graph.py` | k-nearest-neighbour graph on the 0.25° box, with distance, direction, elevation-difference and coastline edge features |
| `gnn.py` | The GNN: 3 edge-conditioned message-passing layers, hidden size 64; point or monotone-quantile head |
| `unetq.py` | The mid-project U-Net architecture (its `ConvBlock` imported read-only) with an n-map output, so it takes the GNNs' 8-quantile head: `train_gnn.py --arch unet --head quantile` |
| `hgraph.py`, `hgnn.py` | Two-level "mini-AIFS" GNN: 0.25° grid → 1° mesh (304 nodes, 4 layers, ~450 km reach) → grid, plus one local terrain-aware layer (`--arch hier`) |
| `train_gnn.py` | Trains the GNN with the U-Net's splits, inputs, losses and early stopping, and saves test predictions |
| `export_existing.py` | Writes test predictions of raw AIFS/IFS, the baselines and the **saved** U-Net weights (no retraining) |
| `compare.py` | Scores every prediction on identical cases: shared mask and 4 sub-regions, 5-day/1000 paired bootstrap, fixed **and 1991–2020** extreme thresholds, ERA5 and IMERG; CRPS/Brier for the quantile head |
| `env_check.py`, `tests/` | Checks before the real runs |
| `run_all.sh` | All runs in priority order |

## Setup (once)
```
git fetch origin
git switch -c final-gnn origin/p3-model
git merge origin/p2-rain
git merge origin/main
# copy the final/ folder into the repo root
conda activate c4                      
export C4_DATA=/path/to/c4data         
```
`$C4_DATA/shared/` must contain `rain_aligned_pakistan.zarr`, `temperature_aligned_complete_cases.nc`,
`era5_static_pakistan.nc` and `tp24_p95wet_era5_pakistan_1991-2020.nc`. The U-Net weights go in `$C4_DATA/processed/model/`.

## Order
```
bash final/run_all.sh check     
bash final/run_all.sh export
bash final/run_all.sh temp
bash final/run_all.sh rain
bash final/run_all.sh dist
bash final/run_all.sh compare
```
Outputs: `results/final/*.csv`, `*_headline.md` and `results/final/gnn_runs.csv`. Predictions and weights are in `$C4_DATA/processed/final/`. Logs are in `$C4_DATA/final_logs/`.

## Design decisions (for the report)
- **Same everything except the network.** Same aligned files, blocked validation (five 14-day blocks), test period Mar–Sep 2026, input channels, residual target, loss, optimiser, early stopping, seeds 0–2. The rain loss is pinball τ=0.5 with amount weighting 1+y/10, the U-Net setting chosen on validation. The loss covers the whole box, as for the U-Net.
- **Nodes** are all 61×73 grid points. Pakistan points are scored; neighbours outside the border still pass messages. **Edges** go to the k=8 nearest neighbours (great-circle distance). They are stored per direction because Δelevation is signed. The graph is static and the coastline is an edge feature, not a cut.
- On a regular grid, k=8 is the 3×3 stencil. What the GNN adds over a CNN is **edge-conditioned, terrain-aware weighting**, not a larger neighbourhood. Its reach (~3 hops, ~75 km) is smaller than the U-Net's, and this is stated in the report. A k=16 run is the sensitivity check.
- **Two-level GNN (`--arch hier`)** follows the encoder–processor–decoder layout of GraphCast and AIFS, adapted to a limited area as in Neural-LAM. The 0.25° grid encodes onto a 1° mesh (each mesh node takes its 24 nearest grid points). Four message-passing layers run on the mesh (8 neighbours each), reaching ~450 km. The decoder sends the result back to each grid point from its 3 nearest mesh nodes, as AIFS does, and one flat grid layer refines it locally. Everything else is identical to the flat GNN. **Flat vs two-level is the ablation:** it separates local, terrain-aware correction from long-range context.
- **U-Net with the quantile head:** the same head, loss, inputs, splits and seeds as the GNN distribution, so the CRPS difference between them can be put down to the spatial operator alone. `extras.py dist` adds a paired difference against the U-Net distribution (`minus_unet_dist`).
- **Distributional rain:** 8 monotone quantiles trained with pinball loss (≈CRPS). The test reports both the median and the quantile whose 50 mm frequency bias is closest to 1 **on validation**. The full distribution is scored with CRPS and Brier scores. A point forecast's CRPS equals its MAE, so all methods share one table.
- U-Net numbers come from the **saved CPU weights** (rescored, not retrained), so the mid-report results are preserved. U-Net seed 0 rain ΔRMSE should come out ≈ −0.08 mm vs ERA5 (−0.077 in `unet_runs.csv`). It may differ slightly because `compare.py` uses the ERA5∩IMERG common sample.
