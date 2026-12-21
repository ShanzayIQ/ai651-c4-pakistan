# Temperature forecast verification (O1)

**Final shared-mask results — Namra Nadeem**

## Data and evaluation

AIFS Single and IFS control forecasts of daily maximum 2-m temperature (Tmax) were verified against ERA5 over Pakistan on a 0.25° grid. The aligned dataset contains 611 complete initialization dates, each with 10 forecast lead days and a 61 × 73 rectangular grid. There were 27 excluded initialization dates; missing source dates were not filled. The aligned data retain the full grid, permitting evaluation on the shared Pakistan mask (1,306 cells) and its four mutually exclusive sub-regions: Indus Plains (498), Coastal Sindh (75), Balochistan (509), Northern Mountains (224). The national mask follows the team's Natural Earth definition; regional boundaries use the shared province groups and elevation file. All continuous metrics are cosine-latitude area-weighted using the team's shared metrics. The held-out test period is March–September 2026, with 214 valid-date cases per forecast lead. Lead day 1 corresponds to the initialization date.

## Raw forecast and baseline performance

AIFS attained lower national MAE and RMSE than IFS control across all ten forecast leads. In the test-period comparison, its negative bias persisted, while IFS's negative bias became smaller with lead time. Lower RMSE does not mean smaller absolute bias at every lead.

**Table 1. National test-period RMSE (°C), selected lead days.**

| Model | Lead 1 | Lead 5 | Lead 10 |
|---|---:|---:|---:|
| AIFS | 1.710 | 1.882 | 2.517 |
| IFS control | 2.344 | 2.395 | 3.226 |
| Persistence | 2.070 | 3.564 | 3.949 |

Persistence repeats the sampled maximum from the previous completed UTC day for each lead. AIFS performs better than persistence at these leads. Climatology is a calendar-day historical mean derived from the 1991–2020 April–June reference, so comparisons with it are restricted to common AMJ target dates.

**Table 2. National held-out AMJ RMSE (°C), 91 cases per lead.**

| Model | Lead 1 | Lead 5 | Lead 10 |
|---|---:|---:|---:|
| AIFS | 1.726 | 1.881 | 2.405 |
| IFS control | 2.337 | 2.366 | 3.227 |
| Persistence | 2.155 | 3.773 | 4.404 |
| Climatology | 3.092 | 3.092 | 3.092 |

AIFS remains the strongest of these four point forecasts at the selected AMJ leads.

![National test baseline comparison](../figures/national_baselines.png)

*Figure 1. Lead-dependent RMSE on the full held-out period and held-out AMJ, respectively.*

## Regional performance

**Table 3. National and regional test RMSE at lead day 1 (°C).**

| Region | AIFS | IFS control |
|---|---:|---:|
| Pakistan | 1.710 | 2.344 |
| Indus Plains | 1.617 | 2.084 |
| Coastal Sindh | 1.431 | 1.402 |
| Balochistan | 1.536 | 1.924 |
| Northern Mountains | 2.315 | 3.727 |

The greatest absolute day-1 regional improvement occurs in the Northern Mountains. Coastal Sindh is an exception: IFS is marginally better at lead day 1. Regional conclusions should not be inferred solely from the national mean.

![Regional test errors](../figures/regional_rmse_by_lead.png)

*Figure 2. Regional test RMSE by lead; all ten leads are included in the final CSV.*

## Statistical uncertainty

Paired moving-block bootstrap intervals use 5-day blocks, 1,000 replicates and the same shared resampling indices for AIFS and IFS. For each resample, spatial error sums are pooled before computing RMSE. Negative AIFS-minus-IFS differences favour AIFS.

| Lead day | AIFS − IFS RMSE (°C) | 95% interval (°C) |
|---:|---:|---|
| 1 | −0.634 | [−0.669, −0.589] |
| 5 | −0.514 | [−0.577, −0.442] |
| 10 | −0.709 | [−0.834, −0.534] |

All ten national intervals exclude zero in favour of AIFS under this paired resampling protocol. These are per-lead percentile intervals; they are not simultaneous confidence bands.

![Paired confidence intervals](../figures/national_bootstrap_5day.png)

*Figure 3. National AIFS-minus-IFS RMSE with 95% five-day bootstrap intervals.*

## Temporal-sampling gap

The sampled daily reference uses 00, 06, 12 and 18 UTC. The ERA5 hourly-derived daily maximum minus the four-sample daily maximum is a temporal-sampling diagnostic rather than forecast error. Across 647 days, the national mean gap is 0.770°C (median 0.707°C). The largest regional mean gap occurs in the Northern Mountains (1.055°C), followed by Coastal Sindh (1.017°C), Indus Plains (0.788°C), and Balochistan (0.599°C).

| National season | Days | Mean gap (°C) |
|---|---:|---:|
| AMJ | 182 | 0.677 |
| DJF | 118 | 0.779 |
| JAS | 184 | 0.732 |
| Other | 163 | 0.911 |

![Sampling gap summaries](../figures/era5_sampling_gap.png)

*Figure 4. Overall regional and national seasonal sampling gaps.*

## Heatwave verification

The percentile heatwave threshold uses ERA5 AMJ 1991–2020 four-sample daily Tmax, with a pooled ±7-day local calendar window clipped to season boundaries. A percentile event requires three consecutive days above the local P95 threshold. The fixed ≥45°C definition is assessed separately. Test windows are evaluated within individual forecasts, and all three valid dates must be in AMJ and the same split. The shared-mask test results contain 89 eligible forecast windows per lead window. Event counts are cosine-latitude area-weighted; POD = hits/(hits+misses), FAR = false alarms/(hits+false alarms), and CSI = hits/(hits+misses+false alarms).

**Table 4. National held-out heatwave event scores, selected windows.**

| Definition | Leads | Model | POD | FAR | CSI |
|---|---|---|---:|---:|---:|
| P95 | 1–3 | AIFS | 0.263 | 0.838 | 0.112 |
| P95 | 1–3 | IFS control | 0.263 | 0.924 | 0.063 |
| P95 | 8–10 | AIFS | 0.113 | 0.939 | 0.042 |
| P95 | 8–10 | IFS control | 0.258 | 0.963 | 0.033 |
| ≥45°C | 1–3 | AIFS | 0.674 | 0.394 | 0.469 |
| ≥45°C | 1–3 | IFS control | 0.595 | 0.408 | 0.422 |
| ≥45°C | 8–10 | AIFS | 0.553 | 0.551 | 0.330 |
| ≥45°C | 8–10 | IFS control | 0.609 | 0.778 | 0.194 |

For P95, AIFS has higher CSI for seven of eight windows and lower FAR for all eight, while IFS generally achieves higher POD at longer leads. Both models exhibit high percentile-event false alarm ratios. For the fixed 45°C definition, AIFS has higher CSI for all eight windows. The two definitions have different event frequencies, and their metrics should not be interpreted as directly comparable event populations.

![Heatwave metrics](../figures/national_heatwave_metrics.png)

*Figure 5. National held-out POD, FAR and CSI by three-day window under both event definitions.*

## Conclusion and limitations

AIFS is the stronger national raw temperature forecast under this verification setup. Its continuous-error advantage is supported by the separate paired bootstrap intervals, but relative performance varies geographically. Higher point forecast skill does not ensure reliable extreme-event detection. The four-sample reference has a measurable temporal-sampling limitation; overlapping heatwave windows and correlated grid cells are not independent national events. The historical reference covers AMJ only. These verified raw results are the baseline for comparison with the separately developed correction models; no correction-model performance is asserted here.
