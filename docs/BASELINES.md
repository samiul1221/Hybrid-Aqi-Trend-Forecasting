# Baselines from the literature: data compatibility check (26 Nov 2026)

For the paper's comparison table. For every paper in `docs/papers/`: what the model is, what it needs as input, and
whether our data can feed it. Code availability checked 26 Nov 2026 (paper text + GitHub search); see the table below. Where no code exists, a
baseline means **our re-implementation from the paper's description** (say so in the paper).

## What our data has

| level | variables | source |
|---|---|---|
| **box inputs** (what our models may use) | 23 simulated sensor features per node and hour: ln PM1 / PM2.5 / PM10, coarse ratio, T, RH, p, fan wind u / v (speed only), rain, light, MQ-7, MQ-135, SGP41 VOC / NOx, clock, AQI-now, PM-valid flag | `data/4_features/grid_u*.npz` (X) |
| cloud-side weather | ERA5 at each station: T, RH, p, u10, v10, precipitation, shortwave radiation (hour t); boundary-layer height | `grid W`, `blh.npz` |
| station metadata | lat, lon, elevation | `grid static`, `data/1_download/stations.csv` |
| **reference station data** (targets only for our models) | PM2.5, PM10, NO2, NH3, CO, O3, benzene, toluene (cleaned); **SO2, NO, NOx, xylenes** (raw only) | `data/2_clean/`, `data/1_download/cpcb/` |
| reference station weather | AT, RH, WS, WD, rain, solar radiation, pressure (raw only; WS / WD cleaned in `wind_cpcb.npz`) | `data/1_download/cpcb/` |
| scope | 32 Delhi-NCR stations, hourly, Jan 2018 - Sep 2026; train 2018-23, val 2024, test 2025-26; 5 hold-out stations | |

**Not in our data:** gridded 2-D fields (pollutants or wind), satellite products (AOD, Sentinel-5P), chemistry-transport-model
output (CMAQ, WRF-Chem, CHIMERE, CAMS), traffic / mobility counts, archived weather FORECASTS before 2022, DEM grids.

**Hard rule:** our models use only the box inputs (true CPCB pollution is a target only). Published station models use
reference pollutant histories as inputs, which is an easier task. So a fair table has two groups (below).

## Paper by paper

| paper | task / model | needs | compatible? | how we would use it |
|---|---|---|---|---|
| **TransNet** (npj Clean Air 2026) | PM2.5, +1..+72 h; GNN with learnable advection-diffusion-reaction operators, wind-informed graph | station PM2.5 history, WRF-forecast weather, station positions | **partly**: all except forecast weather (we have ERA5 actual = oracle; Open-Meteo has past forecasts only from 2022) | already represented by our T3 (ADR) graph model (v1 / E1: no gain at 1-3 h); a TransNet-style re-implementation is possible |
| **DGGNN** (Env. Modelling & Software 2025) | PM2.5; dynamic geographical graph from an ERA5 wind FIELD | 6 pollutants (PM2.5, PM10, SO2, NO2, CO, O3), gridded ERA5 wind, geography | **partly**: pollutants yes (SO2 from raw CPCB), wind only at the 32 stations (a gridded field would need an ERA5 / CDS download) | re-implement with station-point wind (as E1); group A with box features, group B with reference pollutants |
| **WDDSTG-Net** (Sci. Total Environ. 2024) | ozone, 1 h / 24 h; wind-direction dynamic directed graph + GAT + LSTM, also predicts weather | 6 pollutants + weather incl. wind direction | **yes** (re-target to PM2.5 / PM10) | good "wind-dynamic GNN" baseline; our E1 showed wind direction ≈ placebo here |
| **WSDST-GAT** (IJGI 2026) | ozone multi-step; wind speed-and-direction dynamic GAT + Transformer encoder-decoder + co-kriging | station O3 + weather (wind speed / direction) | **yes** (re-target to PM) | second wind-graph baseline (Transformer temporal block) |
| **ST-BernT** (IEEE, distributed unmanned agents) | multi-site AQ; Bernstein-polynomial graph convolution + Transformer; geographic + correlation adjacency | 6 pollutants, lat / lon | **yes** | spectral-graph baseline; correlation adjacency from box sensors (group A) or reference PM (group B) |
| **AIoT virtual sensors** (IEEE IoT J. 2025) | PM2.5 ESTIMATION at unmonitored sites (not forecasting); distance graph + attention; humidity-mechanistic calibration of a PMS7003 | PMS7003 + T / RH (same sensor as ours), CO / NO2 / O3 sensors | **yes** (very close hardware), but a different task | cite for the calibration / virtual-sensor idea; optional nowcast baseline for the hold-out stations |
| **Na et al.** (IEEE Access 2026) | generic time-series; distils a Transformer into a GDC-CNN | any multivariate series | **yes** | our box backbone comes from it; its distillation = our v1 "student" (weaker than v5) |
| **REDNet** (Pattern Recogn. Lett. 2026) | generic edge time-series; two-stage distillation from a foundation model (TTM), 512-step context | any multivariate series | **yes** (needs a 512 h window and the TTM checkpoint) | optional edge-model baseline (group A) |
| **TSMNet** (Applied Soft Computing 2025) | generic lightweight long-horizon forecaster | any multivariate series | **yes** | lightweight box-model baseline (group A) |
| **TopoFlow** (npj Clim. Atmos. Sci. 2026) | gridded PM2.5 etc., +12..96 h; vision transformer with topography attention and wind-guided patches | gridded reanalysis (CAQRA, China) + DEM | **no**: no gridded pollution field for Delhi (CAMS reanalysis ~0.75° would be a substitute) | cite only |
| **KDAQnet** (RS Applications 2026) | daily CH4 / CO / NO2 / O3 / SO2 from satellite; distillation | Sentinel-5P daily satellite columns | **no**: satellite, daily, other pollutants | cite only (distillation for small models) |
| **Mobility GNN** (IEEE JBHI 2025) | city pollution with traffic camera / sensor counts + synthetic data | traffic counts | **no**: no traffic data for Delhi | cite only (future: traffic feeds) |
| **AQ zoning** (IEEE Access 2024) | ANN calibration of a CHIMERE-WRF chemistry model, daily zoning | CTM output | **no**: no CTM output (CAMS forecasts could substitute) | cite only |
| Shmuel et al. (IEEE Access 2026) | distillation from gradient boosting into symbolic regression (tabular) | tabular data | not a forecaster | cite only (method idea) |

## Recommended comparison table (same data, same splits, same windows, same metrics)

**Group A: same inputs as our boxes (simulated sensors; the fair main table)**
- persistence; LightGBM; LSTM; GRU; a small Transformer (PatchTST-style); TSMNet-lite; GDC-CNN box alone (ctx)
- network models on all nodes' sensor features: our GNN T1 (cloud alone), WDDSTG-style wind-dynamic GAT + LSTM,
  ST-BernT-style spectral graph, DGGNN-style dynamic geographical graph
- architecture v4 and **v5**

**Group B (optional, clearly labelled): reference-station inputs** (true CPCB PM2.5, PM10, SO2, NO2, CO, O3 + station
weather), the setting of DGGNN / WDDSTG / ST-BernT / TransNet. An upper bound of what reference monitors would allow,
and the only way to put our numbers next to the published ones. Needs SO2 (and NO, NOx) cleaned from the raw CPCB files.

**Data to add only if wanted:** SO2 / NO / NOx cleaned (easy, raw files exist); gridded ERA5 wind (CDS download, for
DGGNN); archived weather forecasts 2022+ (Open-Meteo historical forecast API, for a TransNet-like setting);
CAMS chemistry forecasts (ECMWF ADS, the strongest missing input, idea for later). Not available: traffic, satellite
at hourly resolution.

## Code availability (checked 26 Nov 2026: each paper's code statement + GitHub search)

| model | official code | how we get it |
|---|---|---|
| **TransNet** | **yes**: `github.com/rijul01/TransNet` ("Code availability" section) | use the official code, adapt the data loader, target and horizon |
| **WDDSTG-Net** | no public code ("available on request") | re-implement from the paper, or e-mail the authors |
| **TSMNet** | no public code ("available on request") | re-implement (small model), or e-mail the authors |
| **REDNet** | no public code ("available on request") | re-implement; needs the public TTM-R2 checkpoint |
| **DGGNN** | none found | re-implement from the paper |
| **ST-BernT** | none found | re-implement from the paper |
| **WSDST-GAT** | none found | re-implement from the paper |
| **Na et al. (GDC)** | none found | our box backbone already re-implements it (notebook 04) |
| KDAQnet, Mobility GNN | yes (`github.com/sudhir7562yadav-creator/KDAQnet`; JBHI paper links GitHub) | not compatible with our data anyway |

**Extra baselines with official code, worth adding** (well-known, widely cited, easy to defend):
- **PM2.5-GNN** (Wang et al., SIGSPATIAL 2020): `github.com/shuowang-ai/PM2.5-GNN`, the classic PM2.5 graph baseline.
- **Time-Series-Library** (Tsinghua, `github.com/thuml/Time-Series-Library`): official implementations of PatchTST,
  DLinear, iTransformer, TimesNet and others, all usable as single-box baselines on our windows.

Even with official code, each model needs adapting: our data loader, our inputs (box sensors), our target
(change of ln PM, +1..+3 h, PM2.5 and PM10), our splits, and the same scoring script as v5.

## Results, phase 1: single-box baselines (27 Nov 2026, `experiments/exp_basebox.py`, Kaggle seikhsam/aqi-exp-basebox)

Same 23 box-sensor inputs, same target, all 2.59 M training windows, 2024 early stopping, 3 seeds, and exactly the
V5-FINAL test windows (150 k seen / 100 k unseen; row and station arrays asserted identical). Skill = 100 (1 − RMSE /
RMSE of "no change"); "ens" = mean of the 3 seeds; last column = RMSE vs v5 (week-block bootstrap, 2000 draws).
Re-implementations following each paper (no official code for TSMNet; DLinear / PatchTST written to the papers).
ctx / v4 / v5 come from V5-FINAL and reproduce its numbers exactly. Full output: `data/6_experiments/basebox/compare_v5.txt`.

| model | params | skill seen (ens) | skill unseen (ens) | PM2.5 +1 h RMSE seen / unseen (µg/m³) | RMSE vs v5 seen / unseen |
|---|---|---|---|---|---|
| persistence | 0 | 0.00 | 0.00 | 22.9 / 23.8 | +30.4 % / +31.8 % |
| DLinear | 386 | 12.80 (12.91) | 14.04 (14.15) | 21.1 / 21.5 | +13.6 % / +13.1 % |
| LightGBM | trees | 17.34 | 19.13 | 20.0 / 20.2 | +7.8 % / +6.6 % |
| TSMNet-lite | 68.8 k | 17.24 (18.36) | 18.32 (19.47) | 19.8 / 20.0 | +6.5 % / +6.1 % |
| PatchTST | 594 k | 17.56 (18.97) | 18.61 (20.06) | 19.6 / 20.0 | +5.7 % / +5.3 % |
| LSTM | 29.4 k | 17.59 (18.47) | 18.78 (19.65) | 19.8 / 20.0 | +6.3 % / +5.9 % |
| GRU | 24.0 k | 17.76 (18.81) | 18.71 (19.78) | 19.7 / 19.9 | +5.9 % / +5.7 % |
| GDC-CNN box alone (ctx) | 14.8 k | 16.83 (17.91) | 18.10 (19.20) | 20.1 / 20.3 | +7.1 % / +6.5 % |
| arch v4 | 15.8 k | 19.97 (20.60) | 21.99 (22.64) | 19.3 / 19.5 | +3.6 % / +1.9 % |
| **arch v5** | 15.8 k | **23.10 (23.32)** | **23.90 (24.12)** | **19.1 / 19.4** | reference |

All CIs exclude 0 (v5 better than every baseline, seen and unseen). Best single-box baseline: PatchTST / GRU
(~+5.5 % RMSE vs v5) with 1.5x to 38x more parameters than v5's box model. Among box-alone models our GDC-CNN is not
the strongest (GRU / PatchTST ≈ 1 skill point better); v5's gain comes from the network (personal forecast + memory),
which these single-box models cannot use. Phase 2 (graph baselines on all nodes) is next.

## Phase 2: graph baselines (started 27 Nov 2026, `experiments/exp_basegraph.py`)
PM2.5-GNN, WDDSTG-Net, DGGNN, ST-BernT, WSDST-GAT-style (= T2 without future weather), TransNet-style (= T3 without
future weather), each trained exactly like our cloud GNN T1 (notebook 04 Part A loop, 27 training stations,
2018-2023, early stopping on 2024), forecasting every box at val / test (hold-out boxes join the 32-node graph). Our GNN
alone (T1) = V5-FINAL's `rhat_pers`. Two Kaggle runs: `samiulseikh/aqi-exp-basegraph1` (pm25gnn, wddstg, dggnn),
`seikhsam/aqi-exp-basegraph2` (stbernt, wsdst, transnet). Scoring: P[unit][row, station] vs the V5-FINAL test windows.

### Results, phase 2 (27 Nov 2026): graph baselines vs v5 (same V5-FINAL test windows; `data/6_experiments/basegraph1/compare_v5.txt`)

| model | params (cloud) | skill seen / unseen | PM2.5 +1 h RMSE seen / unseen | RMSE vs v5 seen / unseen [95 % CI] |
|---|---|---|---|---|
| PM2.5-GNN | 56.5 k | 18.44 / 19.55 | 20.0 / 20.5 | +6.4 [+5.9, +6.8] / +6.0 [+5.4, +6.7] |
| WDDSTG-Net | 60.9 k | 21.36 / 22.46 | 19.3 / 19.6 | +2.6 [+2.1, +3.0] / +2.2 [+1.7, +2.7] |
| DGGNN | 52.7 k | 21.33 / 22.89 | 19.4 / 19.6 | +2.6 [+2.2, +3.1] / +1.6 [+1.2, +2.1] |
| ST-BernT | 119 k | 21.99 / 22.77 | 19.3 / 19.6 | +1.7 [+1.3, +2.2] / +1.8 [+1.3, +2.3] |
| WSDST-GAT-style | 198 k | 22.39 / 23.17 | 19.2 / 19.7 | +1.2 [+0.9, +1.5] / +1.3 [+0.8, +1.7] |
| TransNet-style | 211 k | 22.60 / 23.39 | 19.3 / 19.6 | +0.9 [+0.6, +1.3] / +1.0 [+0.5, +1.4] |
| our GNN alone (T1) | 198 k | 22.58 / 23.34 | 19.2 / 19.6 | +1.0 [+0.8, +1.2] / +1.0 [+0.7, +1.3] |
| **v5** (3-seed box ensemble on the GNN's personal forecast) | 198 k cloud + 15.8 k box | **23.32 / 24.12** | **19.1 / 19.4** | reference |

Reading: v5 beats every graph baseline, all CIs exclude 0, but the margin over the strong graph models is small (about
1 to 2.6 %). The strong graph models are close to each other: wind graphs and the ADR physics block land within ±0.3
skill of our plain distance-graph T1 (consistent with E1 / v1 H2). What v5 adds on top of any cloud graph model is
about 1 % RMSE from the box (fresh readings + node memory) AND it keeps working without the cloud (fallback).
Caveats for the paper: (1) baselines are single models (seed 0), v5 here is its 3-seed box ensemble (per-seed v5 =
23.10 / 23.90, still above every baseline); (2) WDDSTG and DGGNN reached the 40-epoch cap (others stopped early), so
they may be slightly under-trained; (3) these are compact re-implementations of each paper's core idea.

## Phase 3: official TransNet code (started 27 Nov 2026, `experiments/exp_transnet.py`, Kaggle samiulseikh/aqi-exp-transnet)
Official code (MIT, github.com/rijul01/TransNet commit cfebf7b) copied unchanged to `experiments/transnet_official/`;
the notebook pastes its classes verbatim. Changes (none to the model's equations): two methods made loop-free (same
maths: `experiments/check_transnet.py`, max difference 6e-7), output 72 PM2.5 hours -> our 12 outputs, causal inputs in
their 43 slots (their preprocessing leaks the future: whole-series VMD, all-years scalers / PCA, gap filling with future
values; replaced by causal EMA bands of the box PM2.5, PCA of box PM + gas sensors fitted on training years, training-
year scalers), missing targets left out of the loss. 2.83 M parameters. Arms: their recipe (-IOA, Adamax 0.01, batch
32) and their model with our recipe (Huber, AdamW). Note for the paper: in the official code the wind graph compares
the station bearing in RADIANS with the wind direction in DEGREES (`construct_graph`), and the diffusion coefficients
get no gradient (`K[c].item()`); kept as is (we run their code, not a corrected version).

### Results, phase 3 (27 Nov 2026): official TransNet code vs v5 (seikhsam/aqi-exp-transnet; CPU linear solve fix)
| arm | skill seen / unseen | PM2.5 +1 h RMSE | RMSE vs v5 seen / unseen [95 % CI] | epochs |
|---|---|---|---|---|
| official code, their recipe (-IOA, Adamax 0.01) | -3.22 / -2.24 | 27.0 / 27.8 | +34.6 [32.3, 37.1] / +34.7 [31.9, 37.6] | 12 |
| official code, our recipe (Huber, AdamW) | 11.70 / 13.19 | 21.0 / 21.4 | +15.2 [14.2, 16.1] / +14.4 [13.3, 15.5] | 33 |
| our TransNet-style re-implementation (phase 2) | 22.60 / 23.39 | 19.3 / 19.6 | +0.9 / +1.0 | 38 |
Forecasts are sane (correlation with truth 0.29-0.45 their recipe, 0.38-0.57 ours, vs 0.51-0.69 TransNet-style); -IOA
makes them over-dispersed. Likely causes (not tested): output LayerNorm over the forecast hours, +72 h design, 2.83 M
parameters. Full table of all 19 models: share repo `results/tables/`.
