# Experiment log: every hypothesis, how it was tested, what came out, what it means

Written 17 Nov 2026, updated 22 Nov 2026 (E11-E14 added). This is the one file that lists **every experiment run
so far** in this project (v1 training run + experiments E1-E14 for v2): the question, the hypothesis, how it was implemented, the Kaggle notebook that ran
it, the result, the verdict, and the novelty (if any) that came out of it.

- The design itself is in `docs/ARCH_V3.md` (v2 kept for history). Ideas not yet run are in `docs/NOVELTY_IDEAS.md`.
- v1 details are in `docs/ABLATION_FINDINGS.md`.

> **All numbers are on simulated sensor boxes** (`simulator.py`) driven by real CPCB data (2018 - Sep 2026) and
> real ERA5 weather. No real box has been deployed. Treat every number as "evidence the design is worth building".

---

## 0. How to read the numbers

| term | meaning |
|---|---|
| **skill** | `1 − RMSE / RMSE(persistence)` in %. Persistence = "PM stays the same". 0 = no better than that lazy guess. Higher is better. |
| **% RMSE** (or "% error") | change of RMSE of arm A vs arm B. **Negative = A is better.** −1 % means 1 % smaller error. |
| **95 % CI** | week-block paired bootstrap (4 000 resamples of whole test weeks). If the CI contains 0, there is no real difference. |
| **seen / unseen** | the 27 training stations (test years) / the 5 hold-out stations never trained on (new places). |
| **test period** | Jan 2025 - Sep 2026. Train 2018-2023, validation 2024. |
| **kill threshold** | the pass / fail rule, written down **before** the run (E7-E9) and not changed afterwards. |
| **ctx** | the box-alone baseline box model: GDC-CNN + raw "regime" context input (E3). Skill 16.0 seen, 17.5 unseen. |

Numbers in E6, E8, E9 and E10 use the **same box model test windows**, so their skills can be compared across those
tables (ctx scores 16.01 seen in all of them). E1 (cloud graph model, +1..+6 h), E2 (LightGBM probe) and E4 / E7 (saved
unit-0 forecasts) use other samples: compare them only inside their own table.

---

## 1. Where every experiment ran (Kaggle notebooks)

All notebooks are **private** on the Kaggle account `samiulseikh`. Each experiment notebook is **generated** by
`experiments/exp_<name>.py` (it re-uses notebook 04's own cells, so the data and the models are identical) and
pushed with `uv run python experiments/kaggle_exp.py push <name>`. Results are downloaded with
`... kaggle_exp.py get <name>` into `data/6_experiments/<name>/`.

| ID | Kaggle notebook | built by | machine | last run (UTC) | results folder | status |
|---|---|---|---|---|---|---|
| v1 | `samiulseikh/aqi-train` | `notebooks/04_train.ipynb` via `kaggle/kaggle_run.py` | T4 GPU | 4 Oct 2026 (results of 9 Oct) | `data/5_models/kaggle/` | done |
| E1 | `samiulseikh/aqi-exp-wind` | `exp_wind.py` (+ dataset `samiulseikh/aqi-wind-cpcb` from `build_wind_cpcb.py`) | T4 GPU | 14 Nov | `data/6_experiments/wind/` | done |
| E2 | `samiulseikh/aqi-exp-probe` | `exp_probe.py` | CPU | 14 Nov | `data/6_experiments/probe/` | done |
| E3 | `samiulseikh/aqi-exp-student` | `exp_student.py` | CPU | 14 Nov | `data/6_experiments/student/` | done |
| helper | `samiulseikh/aqi-exp-teachpred` | `exp_teachpred.py` | CPU | 14 Nov | `data/6_experiments/teachpred/` | done |
| E4 | none (run locally, no training) | `exp_fusion.py` | laptop | 14 Nov | `data/6_experiments/fusion/` | done |
| E5 | `samiulseikh/aqi-exp-netctx` | `exp_netctx.py` | CPU | 14 Nov | `data/6_experiments/netctx/` | done |
| E6 | `samiulseikh/aqi-exp-split` | `exp_split.py` | CPU | 14 Nov | `data/6_experiments/split/` | done |
| E7 | `samiulseikh/aqi-exp-trigger` | `exp_trigger.py` | CPU | 16 Nov | `data/6_experiments/trigger/` | done |
| E8 | `samiulseikh/aqi-exp-memory` | `exp_memory.py` | CPU | 16 Nov | `data/6_experiments/memory/` | done |
| E9 | `samiulseikh/aqi-exp-buffer` | `exp_buffer.py` | CPU | 16 Nov | `data/6_experiments/buffer/` | done |
| E10 | `samiulseikh/aqi-exp-moredata` | `exp_moredata.py` | T4 GPU | 16 Nov | `data/6_experiments/moredata/` | done |
| E11 | `samseikh/aqi-exp-final` | `exp_final.py` | T4 GPU | 22 Nov | `data/6_experiments/final/` | done |
| E11a | `samseikhnsut/aqi-exp-gnnreg` | `exp_gnnreg.py` | T4 GPU | 22 Nov | `data/6_experiments/gnnreg/` | done |
| E11b | `samseikhnsut/aqi-exp-gnnfirst` | `exp_gnnfirst.py` | CPU | (after E11a) | `data/6_experiments/gnnfirst/` | done |
| E12 | `samiulseikh/aqi-exp-twomodels` | `exp_twomodels.py` | CPU | 22 Nov | `data/6_experiments/twomodels/` | done |
| E13 | `samiulseikh/aqi-exp-faults` | `exp_faults.py` | CPU | 22 Nov | `data/6_experiments/faults/` | done |
| E14 | `samiulseikh/aqi-exp-nodes` | `exp_nodes.py` | CPU | 22 Nov | `data/6_experiments/nodes/` | done |
| E15a | none (laptop, no training) | `e15_events.py` | laptop | 23 Nov | `data/6_experiments/events/` | done |
| E19 | none (laptop, no training) | `e19_fallback.py` (reads `final2/final_preds.npz`) | laptop | 23 Nov | `data/6_experiments/final2/e19_*.csv` | done |
| E16 | `samiulseikh/aqi-exp-placement` | `exp_placement.py` | CPU | 23 Nov | `data/6_experiments/placement/` | done (data v2) |
| E2 rerun | `samiulseikh/aqi-exp-probe` | `exp_probe.py` | CPU | 23 Nov | `data/6_experiments/probe/` (old: `probe_v1/`) | done (data v2) |
| E11a v2 | `seikhsam/aqi-exp-gnnreg` | `exp_gnnreg.py` (fair T1 only) | T4 GPU | 23 Nov | `data/6_experiments/gnnreg_v2/` | done (skill 24.89, v1: 24.97) |
| FINAL | `seikhsam/aqi-exp-final2` | `exp_final2.py` (smoke passed on `samseikhnsut`) | T4 GPU | 23 Nov | `data/6_experiments/final2/` | done |
| ABLATION | `seikhsam/aqi-exp-ablation` | `exp_ablation.py` (smoke passed on `samseikhnsut`) | T4 GPU | 23 Nov | `data/6_experiments/ablation/` | done |
| E18 | `seikhsam/aqi-exp-blh` | `exp_blh.py` (+ `build_blh.py`, dataset `seikhsam/aqi-blh`) | CPU | 23 Nov | `data/6_experiments/blh/` | done |
| E20 | `seikhsam/aqi-exp-physics` | `exp_physics.py` (box physics: NH4NO3 thermodynamics + stability, own sensors only) | CPU | 23 Nov | `data/6_experiments/physics/` | done |
| E17 normal | `samiulseikh/aqi-exp-humidity` | `exp_humidity.py` (data v2) | CPU | 23 Nov | `data/6_experiments/humidity/` | done |
| E17 off | `samseikh/aqi-exp-humidity` | `exp_humidity.py --data aqi-features-h0` (humidity error off: `simulator.HUMIDITY_ERROR = 0`, `data/*_h0`) | CPU | 23 Nov | `data/6_experiments/humidity_h0/` | done |
| V4-FINAL 1/2 | `seikhsam/aqi-exp-v4cloud` | `exp_v4cloud.py` (= exp_gnnreg: cloud GNN from scratch, out-of-fold) | T4 GPU | 23 Nov | `data/6_experiments/v4cloud/` | done (= gnnreg v2 exactly, corr 1.0) |
| V4-FINAL 2/2 | `seikhsam/aqi-exp-v4final` | `exp_v4final.py` (LightGBM after GNN → box: memory, no consensus, fault training, ALL 2.59 M windows; arms ctx / ctx-aug / v4-clean / v4; TFLite export) | T4 GPU | after 1/2 + E20 | `data/6_experiments/v4final/` | done 25 Nov (run 2; run 1 died of memory, kept in `v4final_crash1/`) |
| V5-FINAL 1/2 | `seikhsam/aqi-exp-v5cloud` | `exp_v5cloud.py` (GNN from scratch; personal forecast per box, out-of-fold; GNN weights saved) | T4 GPU | 25 Nov | `data/6_experiments/v5cloud/` | done 25 Nov (= idea-20 forecasts exactly; GNN weights saved) |
| V5-FINAL 2/2 | `seikhsam/aqi-exp-v5final` | `exp_v5final.py` (ALL 2.59 M windows; ctx / ctx-aug / v4 / v5-clean / v5, 3 seeds; ensembles; TFLite) | T4 GPU | after 1/2 | `data/6_experiments/v5final/` | **done 26 Nov: all 3 checks pass** |
| Idea 20 (1/2) | `seikhsam/aqi-exp-pcloud` | `exp_pcloud.py` (GNN personal forecast per box, out-of-fold; hold-out boxes via the 32-station graph) | T4 GPU | 24 Nov | `data/6_experiments/pcloud/` | running (smoke passed) |
| Idea 20 (2/2) | `seikhsam/aqi-exp-personal` | `exp_personal.py` (box corrects the personal forecast; vs regional, placebo, personal-only) | CPU | after 1/2 | `data/6_experiments/personal/` | queued automatically |
| Idea 22 | `samiulseikh/aqi-exp-richmem` | `exp_richmem.py` (memory tables by weekday/weekend and wind sector; placebo = wrong condition) | CPU | 24 Nov | `data/6_experiments/richmem/` | smoke v1 failed (pandas type bug, fixed); v2 smoke + full auto |
| Idea 23 | none (laptop) | `e23_adapt.py` (on-device adaptation from the box's own sensor errors, on FINAL forecasts) | laptop | 24 Nov | `final2/e23_adapt.csv` | done: **fails** (best lam on 2024 = 0) |
| Idea 25 | `samseikhnsut/aqi-exp-gnnlong` | `exp_gnnlong.py` (cloud GNN, 3x samples per epoch, 80 epochs, patience 10) | T4 GPU | 24 Nov | `data/6_experiments/gnnlong/` | running |
| Idea 23 proper | `samiulseikh/aqi-exp-adapt` | `exp_adapt.py` (DENSE hourly forecasts, unit 0, all 32 stations; bias speeds 6 h / 24 h / 1 week / per clock hour; placebo) | CPU | 24 Nov | `data/6_experiments/adapt/` | smoke v1 failed (empty unseen set in smoke, guarded); v2 smoke + full auto |
| Idea 26 | `samiulseikh/aqi-exp-window` | `exp_window.py` (48 h window; helper task: own next-hour RH / T) | CPU | 24 Nov | `data/6_experiments/window/` | smoke + full auto |
| Idea 21 | `seikhsam/aqi-exp-message` | `exp_message.py` (cloud encoder + box trained together; 6 learned bytes vs 6 hand-picked; placebo) | CPU | 24 Nov | `data/6_experiments/message/` | smoke + full auto |
| E15b | none (laptop, no training) | `e15b_box.py` (reads `final2/final_preds.npz`) | laptop | after FINAL | `data/6_experiments/final2/e15b_*.csv` | done |

From 22 Nov runs are spread over the accounts `samiulseikh`, `samseikhnsut`, `samseikh` (and `seikhsam`, unused so
far) to run them in parallel: `kaggle_exp.py push <name> --as <account>`, after `kaggle_exp.py features --as <account>`
copied the `aqi-features` dataset to that account. Smoke outputs of E12-E14 are in `data/6_experiments/<name>_smoke/`.

> **Data version 2 (23 Nov, leak fix).** An audit found that `simulator.py` filled short gas gaps (<= 3 h) by
> interpolation (uses the next, future value: 1.3-2.4 % of hours per gas) and filled long gaps with a month-hour
> typical value computed over ALL years (incl. test). Now: short gaps keep the last value, typical values come from
> 2018-2023 only. Only the 4 gas-sensor features changed (mq7_n, mq135_n, voc_n, nox_n; old/new correlation
> 0.96-0.995); PM, weather, true PM and every window list are identical. Old data v1 was deleted
> on 25 Nov to free disk (regenerable from git history: `simulator.py` before the fix). **Everything up to E15a used data v1**; since all arms of a comparison got the same inputs,
> the comparisons stand. E2 (sensor value, gas sensors directly) is re-run on v2; E16 and the final combined run use
> v2, and the final run re-measures the E11 headline arms as the check. The older kernels `aqi-teacher` and `aqi-forecast` (2-4 Oct)
are earlier versions of the training notebook and are not used for any number here.

> **Note on E8-E10:** these three were first pushed as smoke tests (2 epochs, 4 000 windows). The smoke outputs are
> kept in `data/6_experiments/<name>_smoke/` and mean nothing. The real 3-seed (E10: 2-seed) results were
> downloaded on 17 Nov into `data/6_experiments/<name>/` and are the ones below.

---

## 2. All experiments at a glance

| ID | question | verdict | key number | novelty that came out |
|---|---|---|---|---|
| v1 | Can a box model be trained to match a big cloud graph model? | partly | cloud graph model 20.8, box model 15.0 (S0 14.0) | fair cloud matching; "you can't pass on what the box can't see" |
| E1 | Is "wind adds nothing" real? | **yes, real** | graph −2.6 %; wind = placebo | placebo-controlled wind test (negative result) |
| E2 | Does wind-directed neighbour info help a simple model? Which sensors pay for their power? | no / fans + MQ-7 | neighbours −1.0 % at +1 h, upwind = downwind | sensor value per watt (all 128 subsets) |
| E3 | What makes the box-alone box model better? | ctx input | −0.49 % | (fuzzy gate = interpretable only) |
| E4 | How should box and cloud forecasts be combined? | trigger + path re-base | 66 % of gain at 20 % of messages | event-triggered sending; path re-basing rule |
| E5 | Can a few bytes of network context help the box? | yes, 1 byte | −0.71 % fresh, no harm stale | byte-level context, no-regret (for 1 byte) |
| E6 | Can the box predict only its local difference from a cloud regional forecast? | **yes, best** | −1.58 %; unseen 17.5 → 19.9 | **split cloud-edge forecaster (main claim)** |
| E7 | Can a learned send rule beat the disagreement rule? | **fails** | +0.16 skill (needed +0.5) | negative: simple rule ≈ best possible |
| E8 | Does the node's per-hour memory of its offset help? | **passes** | −1.09 % seen, −0.89 % unseen vs b0 | **node memory (new supporting claim)** |
| E9 | Does a +9 h buffered path keep a stale broadcast useful? | **fails** | stale ≥ 2-3 h ≈ no broadcast; missing hurts | negative: robustness training has a price |
| E10 | Is the box model short of training data? | **yes** | 1 M windows −1.06 %; width 64 adds 0 | (a fix, not a novelty) |
| E11 | Final combined box model on 1 M windows: does mem beat ctx by ≥ 3 %? | **just misses** (seen) | mem vs ctx −2.91 % seen, −3.85 % unseen | headline table with a direct CI; best box model 19.60 / 21.56 |
| E11a/b | Should the regional forecast come from LightGBM beside the graph model, or after / from it? | **after the GNN wins** | stack vs lgb −0.87 % seen, −0.95 % unseen | **GNN-first regional broadcast (cloud design change)** |
| E12 | Two models on the box (fresh split model + ctx fallback) vs one mostly-fresh model? | **switch0 passes** | fresh gain −1.6 % / −2.5 %, never worse than ctx | **no-regret split design (fixes E9)** |
| E13 | Does memory make a faulty PM sensor hurt more? | **mixed** | mem worse on spikes / drift, better on dead / long stuck; fault training fixes most | robustness needs fault-augmented training |
| E14 | How many nodes does the broadcast need? | **passes** | 10 nodes keep 69 % / 77 % of the 27-node gain | node-count curve ("~10 nodes per city") |
| E2 rerun | Same sensor-value question on data v2 (leak fixed) | **holds** | MQ-7 gain 0.53 → 0.48 skill, still 2nd after fans; best set unchanged | confirms E2 on clean data |
| E15a | Does the cloud model catch "Poor" PM hours and their onsets? | reported | onset recall 36-49 % PM2.5 (persistence 0 %), CSI 0.86 vs 0.83 | comparable severe-event table |
| FINAL | Proposed box model (memory + consensus + stacked GNN broadcast + fault training, 1 M windows, data v2) | **all 3 checks pass** | vs ctx −3.08 % seen, −4.30 % unseen; leak check 19.55 / 21.51 | **headline result** |
| ABLATION | Does every component contribute (remove + placebo)? | **5 of 6 yes** (all survive Bonferroni) | memory −1.0 %, forecast −1.7 / −2.5 %, GNN −0.6 / −0.8 %, residual −0.4 / −0.9 %, 1 M data −0.7 / −0.5 %; consensus fails vs its placebo | **consensus filter dropped** |
| E15b | Box severe events, intervals, per station | reported | onset recall 0.46 vs 0.41 (h3); 80 % band covers 78 %; 25/27 + 5/5 stations better; one station (Faridabad) +49 % worse | per-node safeguard needed |
| E19 | Per-node safeguard: fall back to the box-alone model at nodes that do not follow the region? | **passes** | no-truth rule: −0.32 % seen (CI −0.40 to −0.24), unseen unchanged; flags only Faridabad | **self-check rule for every box (design change)** |
| E17 | Is node memory a simulator artefact (humidity error)? | **no: memory is real** | gain −1.28 / −1.24 % (normal) vs −1.49 / −1.31 % (humidity error off); beats placebo in both | **removes the main legitimacy doubt** |
| E18 | Does the mixing height (vertical dilution) help the cloud broadcast? | **fails** (too small) | −0.08 % seen / −0.16 % unseen, real (CI < 0, beats placebo) but below −0.3 % | negative: the GNN already sees dilution; not worth a live data feed |
| E20 | Does a box physics engine (NH4NO3 thermodynamics + stability, own sensors) help? | **fails** | ctx +0.13 / +0.09 %, net −0.01 / −0.07 %; ≈ placebo | negative: the box model already learns T / RH / stability effects |
| Idea 23 | Does on-device self-correction from the box's own sensor errors help? | **fails** | best strength on 2024 = 0; every lam > 0 worse (0.2530 → 0.2607) | memory already removes the persistent part; the rest is hour-to-hour noise |
| Idea 21 | Learned 6-byte message (cloud encoder + box trained together) | **fails (near miss)** | same 8 B: +0.12 / +0.45 % vs hand-picked; 6 extra learned bytes: −0.26 (CI < 0) / −0.35 % (CI < 0), seen just above −0.3; learned ≫ placebo (−2.6 / −3.3 %) | the encoder learns real information; hand-picked forecasts already carry most of it |
| Idea 22 | Richer node memory (weekday / wind sector) | **fails** | −0.07 to +0.05 %, ≈ placebo | one clock-hour table already captures the node's habits |
| Idea 23 proper | On-device adaptation, dense hourly forecasts (521 k) | **fails** (user: drop) | best (1-week, lam 0.5): −0.27 / −0.26 % (CI < 0) but beats placebo by only −0.09 / −0.05 % | a generic bias shrink, not node adaptation |
| Idea 25 | Stronger cloud GNN (3x samples per epoch, 80 epochs, patience 10) | **fails** (worse) | final val 0.3159 vs 0.3106; skill 24.30 vs 24.89; regional skills ~2 points lower | the light schedule stays; confirms the GNN is properly trained |
| Idea 26 (part) | Helper task (own next-hour RH / T) with 24 h window | **fails** | +0.24 % seen (worse), +0.09 % unseen | 48 h arms had NaN inputs (gap bug): fixed, re-running |
| **V5-FINAL** | **Architecture v5 end to end (GNN → personal forecast per box → box with memory; fault training; ALL 2.59 M windows)** | **all 3 checks pass** | **v5 vs box alone −6.59 % seen (CI −7.05 to −6.15), −6.09 % unseen; v5 vs v4 −3.43 / −1.91 %; skill 23.10 / 23.90 (3-model ensemble 23.32 / 24.12)** | **headline of the project** |
| V4-FINAL | Architecture v4 in one chain (cloud GNN → LightGBM after it → box: memory, fault training, ALL 2.59 M windows) | **both checks pass** | v4 vs box alone −3.27 % seen (CI −3.65 to −2.90), −4.27 % unseen; skill 19.97 / 21.99; 3-model average 20.60 / 22.64 | **headline of v4** |
| Idea 20 | Personal cloud forecast per box (box corrects it) | **PASSES, large** | personal vs v4's regional −3.74 % seen / −2.00 % unseen; vs box alone −7.28 / −6.57 %; skill 22.80 / 23.59; box adds −0.67 / −0.70 % on top of the cloud's personal forecast; placebo −6.8 / −5.8 % worse | **v5 candidate: the cloud sends each box its own forecast** |
| Idea 24 | Tiny ensemble (average of 3 seeds) | **gain** | v4: 19.97 → 20.60 seen, 21.99 → 22.64 unseen; fallback: 17.01 → 18.01, 18.44 → 19.47 | cheap: 3 × 15 k parameters on the ESP32 |
| Idea 26 | 48 h box window (NaN bug fixed) | **fails** | +0.05 % seen, −0.28 % unseen (helper task also fails) | 24 h is enough |
| E16 | Where should 10 boxes go? Random vs greedy vs GA vs PSO | **fails** | no method beats a random 10 on test | negative: placement search overfits; site choice hardly matters |

---

## 3. v1: the original cloud-model-to-box-model run (`aqi-train`, notebook 04)

**Kaggle:** `samiulseikh/aqi-train`, T4 GPU, `notebooks/04_train.ipynb` (Part A cloud graph model, Part B box model). Full
write-up: `docs/ABLATION_FINDINGS.md`.

**Hypotheses**
- H1: a graph over all stations (TI-STGNN) forecasts better than one station alone.
- H2: a wind-direction prior and an advection-diffusion-reaction (ADR) physics block improve the graph.
- H3: cloud matching passes the cloud graph model's network knowledge into a 15k-parameter single-station box model.
- H4: copying the cloud graph model's spatial / physics states helps the box model more than copying its forecast.
- H5: every sensor in the fixed pool is useful.

**How:** cloud graph model variants T0 (own station) → T1 (+graph) → T2 (+wind prior) → T3 (+ADR), 3 seeds; out-of-fold
cloud graph model outputs for the box model; box models S0 (alone), S1 (copy forecast), S2 (+ time features / attention),
S3 (+ neighbour state), S4 (+ physics state); sensor ablation (drop one sensor at a time); baselines: linear,
LightGBM, persistence.

**Results**

| hypothesis | result | verdict |
|---|---|---|
| H1 graph | T0 21.7 → T1 23.6 (1-6 h skill) | **supported** |
| H2 wind / ADR | T2 23.6, T3 23.8 (≤ 0.2, noise level) | **rejected** |
| H3 cloud matching | S0 14.0 → S2-T0 15.0 (+0.9); cloud graph model 20.8. Box model keeps only 12-24 % of the cloud graph model's lead | weak |
| H4 spatial-state matching | S3 / S4 worse than S1 / S2 | **rejected** |
| H5 sensors | MQ-7 −0.45, fans −0.26, SGP41 −0.14, BMP280 −0.09; MQ-135, light, rain ≈ 0 | partly |

Deployment check: starting from the box's own (uncalibrated) PM, the AQI colour is right only 43 % of the time
(71 % from the true PM). The level needs co-location calibration.

**What we learned:** the cloud graph model's advantage is *seeing other nodes*. A box that sees only itself cannot be taught
that. This one finding motivated all of v2: **give the box a few bytes of network information instead of trying
to train it into the box model.**

**Novelty out of it:** fair cloud matching (cloud graph model and box model see identical simulated node features, true PM is a
target only), and the negative result "making a single-station box model match the cloud's spatial / physics states hurts".

---

## 4. The v2 experiments, one by one

### E1. Wind re-test (is "wind adds nothing" real?)

- **Kaggle:** `samiulseikh/aqi-exp-wind` (T4 GPU). **Script:** `experiments/exp_wind.py`; measured wind built by
  `experiments/build_wind_cpcb.py` and uploaded as dataset `samiulseikh/aqi-wind-cpcb`.
- **Hypothesis:** v1's "wind adds nothing" may be an artefact of coarse ERA5 wind or of one seed. If wind direction
  matters, the ERA5 wind prior and measured CPCB wind should beat a **placebo** (wind rotated 180°).
- **How:** notebook 04 Part A with two small patches; arms T1 (graph, distance prior), T2-era5, T2-cpcb (measured
  station WS / WD, ERA5 where missing), T2-rot180 (placebo), and T0 / T0-nofuture / T0-noweather (no graph, to split
  the cloud graph model's lead into "neighbours" vs "weather"). 3 seeds; scored overall, by wind-speed bin and by season.
- **Result (skill +1..+6 h, seen):**

| cloud graph model | skill |
|---|---|
| T0 own station, no weather | 22.82 |
| T0 past weather only | 23.01 |
| T0 + future weather (hindcast) | 23.99 |
| **T1 + graph** | **25.97** |
| T2 + ERA5 wind | 26.11 |
| T2 + measured CPCB wind | 26.00 |
| T2 + wind rotated 180° (placebo) | 25.95 |

| comparison | % RMSE | 95 % CI |
|---|---|---|
| graph vs no graph | **−2.60** | −2.93 to −2.27 |
| future weather vs none | −1.27 | −1.61 to −0.94 |
| ERA5 wind vs no wind | −0.19 | −0.40 to +0.03 |
| ERA5 wind vs placebo | −0.21 | −0.43 to +0.01 |
| measured wind vs no wind | −0.04 | −0.24 to +0.15 |

- **Verdict:** the graph is real (−2.6 %). Wind direction is **not**: it equals the placebo. The learned wind
  weight β stays near 0.
- **Why:** ERA5 has only 4 distinct wind series for 32 stations; CPCB vanes disagree by a median 70°; Delhi moves
  as one airshed; at 0-2 m/s air needs 1-4 h to cross 5-15 km (details: `ARCH_V2.md` §11).
- **Novelty:** a **placebo-controlled** wind test (180° rotation, measured vs reanalysis wind, 3 seeds). An honest,
  publishable negative result. Also: the live cloud can use T1 (simpler, same accuracy).

### E2. Model-free probes (LightGBM) and sensor value per watt

- **Kaggle:** `samiulseikh/aqi-exp-probe` (CPU). **Script:** `experiments/exp_probe.py`.
- **Hypotheses:** P1, an upwind-weighted neighbour signal predicts a station's PM change better than a
  distance-weighted (or downwind, placebo) one. P2, a tuned wind-transport kernel finds a clear upwind effect
  (κ > 0). P3, some optional sensors are not worth their power.
- **How:** P1, LightGBM arms with neighbour features weighted by distance / upwind ERA5 / upwind measured / downwind.
  P2, differential evolution tunes `w = d^−p · exp(κ · cos(angle) · min(ws/ws0, 1))`. P3, all 2⁷ = 128 subsets of
  the 7 optional sensors (exhaustive, so no genetic algorithm needed), Pareto front of skill vs power.
- **Result:** distance-weighted neighbours −1.0 % at +1 h (CI −1.59 to −0.42); upwind ≈ downwind placebo;
  κ ≈ 0.69 but only ~0.06 % gain. Sensors (power TODO_VERIFY):

| best set at this power | W | skill |
|---|---|---|
| core (PM + T/RH + clock) | 0.55 | 17.74 |
| + fans | 0.56 | 18.42 |
| + fans, BMP280, SGP41, rain, light | 0.58 | 18.84 |
| + MQ-7 | 0.93 | 19.17 |
| + MQ-135 | 1.73 | 19.22 |

- **Verdict:** neighbours help as a **regional level**, not as directed transport. Fans and MQ-7 are worth it;
  MQ-135 adds +0.04 for +0.8 W.
- **Novelty:** **sensor value per watt** (exhaustive subset search), a design rule for the node. The finding
  "neighbours act as one regional level" led directly to E5 and E6.

### E3. What makes the box-alone box model better?

- **Kaggle:** `samiulseikh/aqi-exp-student` (CPU). **Script:** `experiments/exp_student.py`.
- **Hypotheses:** instance normalisation throws away the absolute level and regime (PM level, RH, season, CO), so
  giving it back helps (ctx). A fuzzy Takagi-Sugeno gate (ANFIS-like) captures regimes better. Weather now / forecast
  helps the box.
- **How:** same GDC-CNN and data as notebook 04, 3 seeds per arm: S0, S0+ctx, FZ (4 Gaussian rules, each with its own
  linear head), S0+wx (weather now + next 3 h, hindcast), S0+wxnow, FZ+wx. Bootstrap vs S0.
- **Result:**

| box model | skill seen | skill unseen | params |
|---|---|---|---|
| S0 | 15.64 | 17.16 | 14 278 |
| **S0 + ctx** | **16.02** | **17.49** | 14 790 |
| FZ (fuzzy) | 15.89 | 17.34 | 21 280 |
| S0 + weather now / past | 15.57 | 17.30 | |
| S0 + weather forecast | 14.85 | 16.52 | |

ctx vs S0: −0.49 % (CI −0.63 to −0.36). Fuzzy vs ctx: +0.02 % (no difference).
- **Verdict:** ctx kept (it is the "box-alone" reference from here on). Fuzzy = ctx but readable (strongest rule:
  "winter, humid, high PM, high CO"). Weather does not help the box.
- **Novelty:** none claimed; the fuzzy gate is an interpretability extra.

### Helper. Saved cloud graph model forecasts (`aqi-exp-teachpred`)

- **Kaggle:** `samiulseikh/aqi-exp-teachpred` (CPU). **Script:** `experiments/exp_teachpred.py`.
- The best v1 cloud graph model (T3, seed 2) forecasts every test hour at unit 0, so E4 could run without waiting for a GPU.

### E4. Cloud-box fusion and messaging

- **Where:** run locally, no training (`experiments/exp_fusion.py`) on the saved forecasts of E1 / helper and E3.
- **Hypotheses:** A, a stale cloud forecast is still useful if moved to "now" correctly. B, sending the personal
  cloud forecast only when cloud and box disagree (the cloud runs a twin of the box model) beats random sending.
  C, online-adaptive blend weights (Bates-Granger, Jacobson / TCP-RTT style) beat fixed weights.
- **How:** A, link dies `a` hours ago, re-base the old forecast (on the box's sensor, or on its own path);
  B, send to the top-k % disagreement hours vs random vs oracle, and under a token bucket (messages per day);
  C, weights from recent errors against the box's own sensor.
- **Result:** box alone 15.66, cloud every hour 23.30.

| % of hours sent | disagreement | random | oracle |
|---|---|---|---|
| 5 | 18.10 | 16.01 | 21.68 |
| 10 | 19.31 | 16.42 | 24.25 |
| **20** | **20.72** | 17.10 | 27.19 |
| 50 | 22.63 | 19.41 | 30.01 |

Stale personal forecast: re-basing on the box's sensor gives **−71 % skill** (worse than nothing); re-basing on the
forecast's own path + fixed blend gives 19.4 at 1 h, 18.3 at 2 h, 17.8 at 3 h (box alone 15.9). Online weights =
fixed when stale, worse when fresh.
- **Verdict:** disagreement-triggered sending keeps ~66 % of the cloud gain at 20 % of the messages (random: ~19 %).
  Path re-basing works, sensor re-basing does not. Fixed blend weights are enough.
- **Novelty:** **event-triggered personal forecasts with a box model twin and a token bucket** (applied from
  networking); the **path re-basing rule** for stale forecasts (small, but a real design rule).

### E5. A few bytes of network context (netctx)

- **Kaggle:** `samiulseikh/aqi-exp-netctx` (CPU). **Script:** `experiments/exp_netctx.py`.
- **Hypotheses:** N1, Delhi stations share one regional signal (clusters). N2, boxes can agree on the regional mean
  by radio gossip without the cloud. N3, **one byte** per hour (regional mean of the boxes' own ln PM2.5, 8-bit)
  helps the box model, and is no-regret when stale or missing.
- **How:** N1, cluster stations by the correlation of their 3-h changes. N2, push-sum gossip within 10 km, 20
  rounds, 20 % packet loss. N3, box models get the regional mean (float, 8-bit, per cluster, or gossip), trained with
  20 % missing and 0-3 h old context plus an age input; scored fresh, 1-3 h old and missing.
- **Result:** one cluster of 28 stations + 4 singletons. Gossip error 0.32 vs city mean (own reading 0.69).

| context | fresh | 1 h | 2 h | 3 h | missing |
|---|---|---|---|---|---|
| **regional mean, 8-bit** | **−0.71 %** | −0.20 % | +0.01 % | +0.09 % | +0.10 % |
| per-cluster, 8-bit | −0.70 % | −0.27 % | −0.02 % | +0.10 % | +0.09 % |
| gossip (no cloud) | −0.33 % | −0.10 % | +0.03 % | +0.13 % | +0.06 % |

- **Verdict:** 1 byte is enough (8-bit = float); per-cluster = city-wide (one airshed); gossip gives half; stale
  and missing are within noise of no context.
- **Novelty:** **byte-level regional context with staleness / dropout training, no-regret for a 1-byte level**.
  (E9 later shows that this no-regret does **not** carry over automatically to the full split model.)

### E6. Split cloud-edge forecaster (the main result)

- **Kaggle:** `samiulseikh/aqi-exp-split` (CPU). **Script:** `experiments/exp_split.py`.
- **Hypothesis:** the cloud, averaging many noisy boxes, can forecast the city-wide change well; the box should then
  only predict **its own local difference** (common-mode rejection). Also: custom trend / AQI losses improve
  direction or category accuracy.
- **How:**
  - Regional forecaster: LightGBM, 6 outputs (city-mean true ln-PM change, PM2.5 / PM10, +1..+3 h) from regional
    means of the boxes' own sensors + current ERA5 + clock; **out-of-fold** over 3 two-year blocks.
  - Box model arms (GDC-CNN + ctx, 3 seeds): ctx; denoise (consensus filter `d_i = R + EWMA_24h(S_i − R)`);
    split (6 regional forecasts + gap to region as inputs); **split-res** (output = `R̂ + s · Dense6(...)`);
    ctx-trend (Huber + hinge on wrong direction); ctx-aqi (errors weighted near CPCB breakpoints).
  - All arms trained with a **fresh** broadcast (no staleness training).
- **Result:**

| arm | skill seen | skill unseen | direction acc. | % RMSE vs ctx (CI) |
|---|---|---|---|---|
| ctx | 16.01 | 17.48 | 69.8 % | |
| consensus filter | 16.83 | 18.56 | 70.4 % | −0.90 (−1.05 to −0.74) |
| split | 17.46 | 19.34 | 71.0 % | −1.43 (−1.72 to −1.14) |
| **split-res** | **17.73** | **19.92** | **71.3 %** | **−1.58 (−1.90 to −1.27)** |
| trend loss | 15.62 | 16.93 | 69.6 % | +0.64 (worse) |
| AQI loss | 15.59 | 16.97 | 69.6 % | +0.38 (worse) |
| regional forecast only | 11.06 | 14.44 | 67.3 % | |

- **Verdict:** **strongly supported.** Most of the gain comes from giving the box the broadcast; the residual output
  adds −0.16 % (not significant alone) and is kept for interpretability. Custom losses are worse.
- **Novelty:** **the split cloud-edge forecaster** (main contribution): the cloud forecasts the shared regional
  change in a few bytes, the MCU model predicts only the local difference. Largest gain at new places (+2.4 skill).
  Negative result: custom trend / AQI losses hurt.

### E7. Learned send rule

- **Kaggle:** `samiulseikh/aqi-exp-trigger` (CPU). **Script:** `experiments/exp_trigger.py`.
- **Hypothesis:** the oracle in E4 (27.2 at 20 %) is far above the disagreement rule (20.7). A model that predicts
  the benefit of sending, from what the cloud knows at hour t, can close part of that gap.
- **How:** target = (box error)² − (cloud error)² of that hour (true PM as target only). Inputs: both forecasts and
  their gaps, the cloud graph model's +4..+6 h, the city-mean cloud graph model forecast, the box's uploaded sensors, clock. LightGBM fitted
  on the **first half** of the test period, every rule scored on the **second half** (saved forecasts exist only for
  the test period). **Kill:** learned − disagreement < +0.5 skill at 20 %, or CI contains 0.
- **Result:** box alone 15.87, cloud always 23.53 (second half).

| % sent | random | disagreement | learned | oracle | learned vs disagreement (CI) |
|---|---|---|---|---|---|
| 5 | 16.22 | 18.38 | 18.44 | 21.98 | −0.07 (−0.23 to +0.09) |
| 10 | 16.61 | 19.59 | 19.63 | 24.55 | −0.05 (−0.23 to +0.14) |
| **20** | 17.31 | 20.97 | **21.12** | 27.48 | **−0.20 (−0.34 to −0.05)** |
| 50 | 19.58 | 22.87 | 22.98 | 30.23 | −0.14 (−0.25 to −0.03) |

Token bucket: best gain +0.26 skill at 4 and 6 messages / day; none at 1, 2 or 12.
- **Verdict:** **fails** (+0.16 skill vs +0.5 required). The cloud-box gap carries ~42 % of the model's importance;
  nothing else reaches 6 %.
- **Novelty:** negative result: **the simple disagreement rule is close to the best the cloud can do** with what it
  knows; the oracle gap is mostly unpredictable luck.

### E8. Node memory of its "usual self"

- **Kaggle:** `samiulseikh/aqi-exp-memory` (CPU, ~10 min per arm, 3 seeds). **Script:** `experiments/exp_memory.py`.
- **Hypothesis:** the consensus filter keeps one 24-h average offset from the region, blind to the clock. Local
  sources (traffic peaks, evening burning) repeat at the same hours and differ by site. A per-clock-hour memory of the
  box's offset from the region tells the box model (a) how unusual it is now and (b) how its offset usually moves in
  the next 1-3 h. The gain must be **site-specific**, so another node's table (placebo) must not give it.
- **How:**
  - offset `o_i(t) = own ln PM_i(t) − R(t)` (R = regional mean from the broadcast; no true PM)
  - memory `M_i(c)` = EWMA over past days (half-life 10 days) of `o_i` at clock hour c (24 × 2 = 48 numbers in flash)
  - surprise = `o_i(t) − M_i(clock t)` (2 numbers); profile = `M_i(clock t+h) − M_i(clock t)`, h = 1..3 (6 numbers)
  - the entry for t+h was last updated at t+h−24, so there is no future data
  - arms: split-res; **b0** = split-res + consensus filter; mem = b0 + surprise + profile; mem-surprise;
    mem-profile; mem-placebo (every node reads the table of node i+7)
  - **Kill:** mem vs b0 weaker than −0.3 %, or CI contains 0, or mem does not beat placebo with CI excluding 0.
- **Result (3 seeds):**

| arm | skill seen | skill unseen | +1 h PM2.5 skill (seen) | direction acc. | category acc. |
|---|---|---|---|---|---|
| split-res | 17.73 | 19.92 | 11.45 | 71.26 % | 71.05 % |
| b0 (split-res + consensus) | 17.97 | 20.29 | 11.73 | 71.40 % | 71.14 % |
| mem-placebo | 18.03 | 20.31 | 11.77 | 71.43 % | 71.14 % |
| mem-surprise | 18.24 | 20.74 | 11.93 | 71.57 % | 71.17 % |
| mem-profile | 18.46 | 20.56 | 12.13 | 71.65 % | 71.29 % |
| **mem (both)** | **18.90** | **21.06** | **12.52** | **71.92 %** | **71.42 %** |

| comparison | seen % RMSE (CI) | unseen % RMSE (CI) |
|---|---|---|
| b0 vs split-res | −0.27 (−0.35 to −0.19) | −0.44 (−0.63 to −0.25) |
| **mem vs b0** | **−1.09 (−1.27 to −0.91)** | **−0.89 (−1.07 to −0.70)** |
| mem vs placebo | −0.92 (−1.08 to −0.76) | −0.77 (−0.96 to −0.58) |
| mem-surprise vs b0 | −0.38 | −0.61 |
| mem-profile vs b0 | −0.56 | −0.29 |
| placebo vs b0 | −0.17 | −0.12 |

- **Verdict:** **passes all three kill conditions**, on seen and unseen stations. Surprise and profile each help and
  together help more than either. The placebo gets only ~1/6 of the gain, so the gain is **site-specific**.
- **What we learned:** the box's own daily pattern of "how I differ from the city" is real information the box model
  does not extract from its 24-h window by itself. The consensus filter, by contrast, adds only −0.27 % on top of
  split-res (its −0.90 % alone overlaps with what the broadcast already gives).
- **Novelty:** **node memory**: a 48-number per-clock-hour table of the node's offset from the regional broadcast,
  0 extra bytes on the link, ~300 parameters. It is the part of the split design that is about **the node itself**:
  the cloud gives the common part, the node remembers its own habits. Borrowed idea (error-correction / climatology
  anomalies), so claim it as an applied, placebo-controlled component, not a new algorithm. (Honest note: the cloud
  could also compute this table from the uploads; doing it on the node costs no bytes and keeps the table on the box.)

### E9. Buffered broadcast ("send the plan, not the next step")

- **Kaggle:** `samiulseikh/aqi-exp-buffer` (CPU, ~14 min per arm, 3 seeds). **Script:** `experiments/exp_buffer.py`.
- **Hypothesis:** a +1..+3 h broadcast is useless after 3 h because it no longer covers any future hour. A +1..+9 h
  regional path, shifted along by the box (`change = path[a+h] − path[a]`), should keep most of its value at 3 h.
- **How:** regional LightGBM forecasts 18 outputs (+1..+9 h × 2 pollutants). Arms (all split-res, residual output):
  ctx (no broadcast), short (+1..+3 h; at age a only horizons with a+h ≤ 3 exist), long (+1..+9 h). Broadcast arms
  also get the region-minus-own gap at broadcast time, the age and "have" flags. **All arms trained with a random
  age 0-6 h and 15 % missing** (so only ~1 in 8 training samples is fresh). Scored at ages 0, 1, 2, 3, 4, 6 h and
  missing. **Kill:** at 3 h, long keeps < 40 % of its fresh gain vs ctx, or CI of long vs short at 3 h contains 0;
  and long at age 0 must not be worse than short by > 0.2 %.
- **Result (skill, 3 seeds; ctx = 16.01 seen, 17.48 unseen at every age):**

| arm | stations | age 0 | 1 h | 2 h | 3 h | 4 h | 6 h | missing |
|---|---|---|---|---|---|---|---|---|
| short | seen | 16.19 | 15.82 | 15.98 | 16.01 | 16.01 | 15.99 | 16.00 |
| long | seen | **16.68** | 16.19 | 16.12 | 15.99 | 15.87 | 15.73 | **15.42** |
| short | unseen | 18.22 | 17.33 | 17.46 | 17.36 | 17.36 | 17.38 | 17.38 |
| long | unseen | **18.59** | 17.93 | 17.84 | 17.72 | 17.56 | 17.39 | **16.59** |

| % RMSE (CI) | age 0 | 1 h | 3 h | missing |
|---|---|---|---|---|
| long vs ctx, seen | −0.58 (−0.86 to −0.29) | +0.02 (n.s.) | +0.27 (+0.05 to +0.52) | **+1.01 (+0.77 to +1.28)** |
| long vs ctx, unseen | −1.17 (−1.48 to −0.85) | −0.34 (−0.59 to −0.08) | −0.09 (n.s.) | **+1.38 (+1.04 to +1.77)** |
| long vs short, seen | −0.45 (−0.67 to −0.26) | −0.32 | +0.14 (n.s.) | +0.87 |
| long vs short, unseen | −0.33 | −0.62 | −0.36 (−0.62 to −0.09) | +1.13 |

- **Verdict:** **fails.** At 3 h the long path keeps nothing on seen stations (slightly worse than ctx) and ~7 % of
  its fresh gain on unseen ones. Long does beat short for ages 0-3 h on unseen stations and 0-1 h on seen ones.
- **What we learned (more important than the idea itself):**
  1. **Staleness training costs most of the fresh gain.** The same split-res trained with a fresh broadcast (E6)
     scores 17.73; trained with random ages 0-6 h and 15 % missing it scores 16.19 (short) / 16.68 (long) when fresh.
     The model can't fully trust a broadcast that is usually old.
  2. **A missing broadcast now hurts** (+1.0 % seen, +1.4 % unseen for long). With the residual output
     `R̂ + correction`, a missing R̂ is set to 0 and the model has to produce the whole change from the correction
     alone, which it saw in only 15 % of training. So the "no-regret" result of E5 (1-byte level, plain input) does
     **not** carry over to the full split model.
  3. A longer path helps **even when fresh** (long vs short at age 0: −0.45 % seen), so the +4..+9 h part carries
     useful information about the regional trajectory.
- **Novelty:** negative / design result: **for a cloud-assisted MCU model, robustness to stale links has an accuracy
  price, and a residual output makes a missing broadcast harmful**. Fix to test next: keep two models on the box
  (split model when the broadcast is fresh, ctx box model otherwise), see Section 7.

### E10. Does the box model need more training data?

- **Kaggle:** `samiulseikh/aqi-exp-moredata` (T4 GPU, 2 seeds). **Script:** `experiments/exp_moredata.py`.
- **Hypothesis:** every box model so far trained on 200 000 of the 2.6 M training windows. The cloud graph model's lead over the
  box model (~6 skill) is larger than the graph explains (~2), so the box model may be short of data, or of width.
- **How:** the same S0+ctx box model, same validation and test windows; train on 200k (reference), 1 M random training
  windows (27 training stations, 2018-23), and 1 M at width 64. No kill threshold (a diagnosis).
- **Result:**

| run | skill seen | skill unseen | params | % RMSE vs 200k, seen (CI) | unseen (CI) |
|---|---|---|---|---|---|
| 200k, width 32 | 15.96 | 17.46 | 14 790 | | |
| **1 M, width 32** | **16.82** | **18.07** | 14 790 | **−1.06 (−1.30 to −0.81)** | **−0.77 (−1.11 to −0.43)** |
| 1 M, width 64 | 16.58 | 17.97 | 48 006 | −1.00 | −0.84 |

1 M width 64 vs 1 M width 32: +0.06 % seen, −0.08 % unseen (no difference).
- **Verdict:** **the box model is data-limited, not size-limited.** 5× more windows gives about as much as the ctx
  input and the consensus filter together; doubling the width gives nothing.
- **What we learned:** the 15k-parameter box model is big enough for the ESP32; every arm of the final comparison
  should be trained on ≥ 1 M windows. Not a novelty, but it changes every number before the paper.

### E11. Final combined box model on 1 M training windows

- **Kaggle:** `samseikh/aqi-exp-final` (T4 GPU, 3 seeds). **Script:** `experiments/exp_final.py`.
- **Hypothesis:** E6 (split-res), E8 (consensus + memory) and E10 (more data) add up. Training every arm on the same
  1 M windows gives one clean headline table and the direct mem-vs-ctx bootstrap that E6 + E8 did not have.
- **How:** the E8 arms ctx, split-res, b0 (+ consensus), mem (+ node memory), all on the same 1 M random training
  windows (27 training stations, 2018-23), same test windows as E6 / E8. Broadcast source = LightGBM (current design).
- **Kill threshold (fixed before):** mem vs ctx ≤ −3 % RMSE with a CI below 0 on seen AND unseen stations.
- **Result:**

| arm | skill seen | skill unseen | % RMSE vs ctx, seen (CI) | unseen (CI) |
|---|---|---|---|---|
| ctx | 16.77 | 18.02 | | |
| split-res | 18.29 | 20.16 | −1.60 (−1.89 to −1.32) | −2.39 (−2.77 to −2.01) |
| b0 | 18.61 | 20.72 | −1.78 (−2.07 to −1.49) | −2.89 (−3.32 to −2.47) |
| **mem** | **19.60** | **21.56** | **−2.91 (−3.21 to −2.61)** | **−3.85 (−4.37 to −3.33)** |
| cloud regional only | 11.06 | 14.44 | | |

mem vs b0: −1.15 % seen, −0.99 % unseen (both CIs below 0). b0 vs split-res: −0.19 % / −0.51 %.
- **Verdict:** **just misses the pre-registered rule on seen stations** (−2.91 % vs the −3 % needed; unseen passes).
  It must be reported as "missed the threshold". The gain itself is large and its CI is far from 0.
- **What we learned:** every component still helps with 5× more data, and mem (19.60 / 21.56) is the best box model
  so far. The relative gain shrinks because the box-alone model also gets better with 1 M windows (16.01 → 16.77).

### E11a / E11b. Where should the regional forecast come from? (LightGBM in parallel vs after the graph model)

- **Kaggle:** E11a `samseikhnsut/aqi-exp-gnnreg` (T4 GPU), E11b `samseikhnsut/aqi-exp-gnnfirst` (CPU, 3 seeds).
  **Scripts:** `experiments/exp_gnnreg.py`, `experiments/exp_gnnfirst.py`.
- **Question:** today LightGBM makes the regional broadcast BESIDE the cloud graph model. Would it be better built
  FROM the graph model (its own regional mean), or with LightGBM AFTER it (stacked on the graph forecasts)?
- **How:** E11a makes the graph model's (T1) regional +1..+3 h forecast for every hour, out-of-fold (3 blocks of
  training hours ± 30 h, overlap asserted 0). E11b trains the E6 split-res box model with each source: ctx, lgb
  (parallel, current), gnn (graph only), stack (LightGBM after the graph), gnn-shifted (placebo: one week earlier),
  gnn-oracle (upper bound only).
- **Fairness fix (22 Nov, before the full run):** T1 in E1 reads ERA5 ACTUAL future weather (+1..+6 h), worth ~1.3 %
  RMSE in E1, while LightGBM only sees the weather of hour t. The decision arms (gnn, stack) therefore use T1 with
  future weather OFF; the oracle version is kept only as `gnn-oracle`, outside the rule.
- **Rule (fixed before):** GNN-first wins if gnn or stack beats lgb by ≤ −0.3 % RMSE with CI below 0 on seen AND
  unseen; a tie keeps the parallel design (cheaper, independent of the graph model); a CI above 0 means parallel is better.
- **E11a result (done, 269 min):** fold overlap 0 in every fold, 100 % of hours filled. Graph model skill on test
  (+1..+6 h, seen): fair T1 **24.97**, oracle **26.08** (E1: 26.12, so the run reproduces E1; future weather is worth
  ~1.1 points). Regional forecast skill (vs the true city-wide change, test): fair GNN **26.9-34.4** over the 6
  outputs, against LightGBM's **~26.5** mean (E14, 27 nodes): the graph model looks like the better regional source.
- **E11b result (3 seeds; ctx and lgb reproduce E6 exactly: 16.01 / 17.48, 17.73 / 19.92):**

| source of the regional broadcast | regional skill (test) | box skill seen | unseen | % RMSE vs lgb, seen (CI) | unseen (CI) |
|---|---|---|---|---|---|
| none (ctx) | | 16.01 | 17.48 | | |
| lgb (parallel, old design) | 26.48 | 17.73 | 19.92 | | |
| gnn (graph model only) | 30.56 | 18.31 | 20.36 | −0.69 (−0.99 to −0.40) | −0.54 (−0.87 to −0.20) |
| **stack (LightGBM after the GNN)** | **31.46** | **18.45** | **20.67** | **−0.87 (−1.09 to −0.68)** | **−0.95 (−1.20 to −0.71)** |
| gnn-oracle (future weather, upper bound) | 30.91 | 18.11 | 20.29 | −0.47 | −0.47 |
| gnn-shifted (placebo, one week earlier) | −1.09 | 15.07 | 16.74 | worse than ctx (+1.4 / +1.1 %) | |

- **Verdict:** **GNN-first wins** under the pre-registered rule: both gnn and stack beat lgb by more than 0.3 % with
  CIs below 0 on seen AND unseen stations. The placebo loses the whole gain (it is even worse than no broadcast), so
  the gain is time-specific information, not an artefact. Stack (LightGBM after the GNN) is the best source.
- **What we learned:** the cloud graph model makes a better regional forecast than LightGBM on regional means
  (30.6 vs 26.5 skill), and that carries through to the box (stack: −0.9 % RMSE vs the old design). ERA5 future
  weather does NOT help the box (oracle ≈ fair, slightly worse), so the deployable fair version loses nothing.
  **Design change:** the cloud's regional broadcast = LightGBM stacked on the graph model's regional forecast.
  Cost: the broadcast now depends on the graph model running (fallback: plain lgb).

### E12. Two models on the box (the fix for E9)

- **Kaggle:** `samiulseikh/aqi-exp-twomodels` (CPU, 3 seeds). **Script:** `experiments/exp_twomodels.py`.
- **Hypothesis:** E9 showed that one model trained for every broadcast age is weak when fresh, and that a missing
  broadcast hurts it. Either keep two models on the box (switch), or train one model on mostly-fresh ages.
- **How:** E9 split-res box model and E9 "short" broadcast (+1..+3 h, flags for horizons that no longer exist).
  Arms: ctx; fresh (trained only at age 0); mostly (70 % age 0, 15 % age 1-2 h, 15 % missing); switch0 / switch1 =
  fresh model while the broadcast is ≤ 0 / ≤ 1 h old, ctx otherwise (built from the saved forecasts, no training).
- **Kill threshold (fixed before):** at age 0 within +0.2 % RMSE of fresh AND with a missing broadcast within +0.1 % of ctx.
- **Result (skill, mean of 3 seeds):**

| arm | age 0 | 1 h | 2 h | 3 h | 6 h | missing |
|---|---|---|---|---|---|---|
| ctx (seen) | 16.01 | 16.01 | 16.01 | 16.01 | 16.01 | 16.01 |
| fresh (seen) | **17.72** | 13.39 | 11.72 | 9.56 | 8.56 | 8.87 |
| mostly (seen) | 17.32 | 16.07 | 15.82 | 14.54 | 13.88 | 14.89 |
| **switch0 (seen)** | **17.72** | 16.01 | 16.01 | 16.01 | 16.01 | 16.01 |
| ctx (unseen) | 17.48 | 17.48 | 17.48 | 17.48 | 17.48 | 17.48 |
| fresh (unseen) | **19.89** | 14.38 | 12.38 | 10.02 | 8.98 | 9.58 |
| mostly (unseen) | 19.37 | 17.46 | 17.08 | 15.54 | 14.96 | 15.99 |
| **switch0 (unseen)** | **19.89** | 17.48 | 17.48 | 17.48 | 17.48 | 17.48 |

fresh vs ctx at age 0: −1.58 % seen, −2.50 % unseen. At age 1 h fresh is already +2.41 % / +2.98 % WORSE than ctx.
mostly vs fresh at age 0: +0.30 % / +0.48 % (fails); mostly vs ctx with a missing broadcast: +1.74 % / +2.22 % (fails).
- **Verdict:** **switch0 passes** (by construction it is the fresh model at age 0 and ctx otherwise). switch1 also
  passes the written rule, but the rule did not check age 1 h, where switch1 is 2.4-3.0 % worse than ctx: **switch1 is
  rejected**. mostly fails both parts.
- **What we learned:** the split model is only worth using with a broadcast from the CURRENT hour. The no-regret box
  keeps two small models (~2 × 15 k parameters) and switches to the box-alone model as soon as the broadcast is 1 h old.
  This turns E9's negative result into a design rule.

### E13. Fault robustness (faulty PM sensor)

- **Kaggle:** `samiulseikh/aqi-exp-faults` (CPU, 3 seeds). **Script:** `experiments/exp_faults.py`.
- **Hypothesis:** consensus and node memory read the box's own PM history, so a faulty PM sensor may hurt the full
  model more than the box-alone model.
- **How:** faults written into the PM channels of the grids (so every input sees them): stuck (frozen at the start
  value), drift (+30 %), spike (20 % of hours read 5×), dead (PM channels 0, pm_mask 0); 6 h, 24 h, 7 d; one episode per
  station every duration + 14 days at a random offset. Scored on test windows whose base hour lies inside an episode
  (2.6 k-50 k seen windows per case), loss = skill on the same windows without the fault minus skill with it.
  Arms: ctx, b0, mem, mem-aug (mem trained on grids with ~10 % random faults). Cloud regional forecast not re-run.
- **Kill threshold (fixed before):** mean fault loss of mem ≤ ctx on seen AND unseen.
- **Result (skill points lost, seen stations, mean of 3 seeds; unseen is similar):**

| fault | hours | ctx | b0 | mem | mem-aug |
|---|---|---|---|---|---|
| dead | 6 / 24 / 168 | 435 / 415 / 128 | 196 / 147 / 39 | 210 / 153 / 41 | **18 / 16 / 8** |
| drift +30 % | 6 / 24 / 168 | 1.1 / 1.0 / 0.1 | 1.3 / 1.0 / 0.1 | 1.7 / 1.3 / 0.2 | **0.4 / 0.4 / −0.1** |
| spike | 6 / 24 / 168 | 16 / 18 / 19 | 24 / 25 / 26 | 32 / 35 / 36 | **4 / 5 / 7** |
| stuck | 6 / 24 / 168 | 8.1 / 13.5 / 14.2 | 9.9 / 11.6 / 7.4 | 11.1 / 12.5 / 8.2 | 7.9 / 9.5 / 7.5 |

Clean skill (no fault): ctx 16.01 / 17.48, b0 17.97 / 20.29, mem 18.90 / 21.06, mem-aug 18.30 / 20.58.
- **Verdict:** the written rule **passes, but only because the dead-sensor cases dominate the mean**. Per fault the
  answer is **mixed**: mem loses MORE than ctx on spikes and drift (memory and consensus spread a bad reading into more
  inputs), and less on dead and long stuck sensors. A dead sensor stored as zeros wrecks every model trained on clean
  data (losses in the hundreds of skill points).
- **What we learned:** fault-augmented training (mem-aug) removes most of the damage (dead 8-18 instead of 128-435,
  spike 4-7 instead of 32-36) for −0.5 to −0.6 clean skill. The real box needs fault-augmented training and/or a
  firmware dead-sensor flag with a fallback. Not done yet: the virtual-sensor fallback (idea 14).

### E14. How many nodes does the broadcast need?

- **Kaggle:** `samiulseikh/aqi-exp-nodes` (CPU, 3 seeds). **Script:** `experiments/exp_nodes.py`.
- **Hypothesis:** the regional broadcast needs enough nodes to see the city-wide change; fewer nodes = noisier broadcast.
- **How:** LightGBM regional forecast and regional level R rebuilt from K = 5, 10, 15, 27 nodes (nested random subsets
  of the 27 training stations, one draw). Every box still receives the broadcast. E6 split-res box model, 200 k windows.
- **Kill threshold (fixed before):** at 10 nodes ≥ half of the 27-node gain over ctx, seen AND unseen.
- **Result:**

| nodes | broadcast skill (vs 27-node target) | box skill seen | unseen | % RMSE vs ctx, seen (CI) | unseen (CI) |
|---|---|---|---|---|---|
| 0 (ctx) | | 16.01 | 17.48 | | |
| 5 | 22.41 | 16.86 | 19.07 | −0.56 (−0.88 to −0.22) | −1.51 (−1.89 to −1.11) |
| 10 | 24.59 | 17.30 | 19.43 | −1.09 (−1.38 to −0.79) | −1.94 (−2.30 to −1.57) |
| 15 | 25.49 | 17.42 | 19.56 | −1.22 (−1.54 to −0.91) | −2.10 (−2.50 to −1.71) |
| 27 | 26.48 | 17.73 | 19.92 | −1.58 (−1.90 to −1.27) | −2.51 (−2.89 to −2.13) |

The 27-node arm reproduces E6 split-res exactly (17.73 / 19.92), and ctx reproduces E6 (16.01 / 17.48).
- **Verdict:** **passes.** 10 nodes keep 69 % (seen) / 77 % (unseen) of the full gain; 5 nodes keep 36 % / 60 %.
- **What we learned:** the gain grows with every added node and has not levelled off at 27, but ~10 nodes already
  give most of it. Unseen (new) sites benefit even from 5 nodes. Limitation: one random subset per K.

### E15a. Severe-event scores of the cloud graph model (no training)

- **Script:** `experiments/e15_events.py` (laptop, reads the saved test forecasts of `aqi-exp-teachpred`).
- **Why:** published AQI papers report recall / precision / false alarms at a severe threshold; RMSE skill alone is
  not comparable.
- **How:** event = PM at t+h is CPCB "Poor" or worse (PM2.5 > 90, PM10 > 250 ug/m3; 24-h breakpoints on hourly
  values, a proxy). Onset = not Poor at t, Poor at t+h. Forecast level = (1 + PM_t) exp(predicted change) - 1.
  Unit 0, 27 training stations, test 2025-26. Reference: persistence (cannot forecast an onset).
- **Result (PM2.5; PM10 is similar, a little lower):**

| h | Poor+: recall / precision / CSI (cloud) | persistence | onset: recall / precision / false-alarm rate (cloud) |
|---|---|---|---|
| 1 | 0.92 / 0.93 / 0.86 | 0.91 / 0.91 / 0.83 | 0.36 / 0.61 / 1.1 % |
| 2 | 0.89 / 0.90 / 0.81 | 0.86 / 0.86 / 0.75 | 0.45 / 0.64 / 1.9 % |
| 3 | 0.87 / 0.88 / 0.78 | 0.82 / 0.82 / 0.69 | 0.49 / 0.67 / 2.3 % |

- **What we learned:** "is it Poor" is easy (persistence already gets 0.83 CSI); the useful number is the **onset**:
  the cloud model catches 36-49 % of the hours that turn Poor, with 61-67 % of its warnings correct. Caveat: hindcast
  with ERA5 future weather. Still to do (E15b, from the final combined run, which will save its forecasts): the same
  table for the box model, 10-90 % intervals for the box calibrated on 2024 (split-conformal), and reconciliation.

### E16. Where should a city put its boxes? (random vs greedy vs genetic algorithm vs particle swarm)

- **Kaggle:** `samiulseikh/aqi-exp-placement` (CPU, 3 seeds, data v2). **Script:** `experiments/exp_placement.py`.
- **Hypothesis:** E14's 10 nodes were a random draw; a search over the C(27, 10) = 8.4 M sets finds a better 10.
  Do metaheuristics (GA, PSO) beat plain random search or a greedy rule at the same budget?
- **How:** fitness = skill of a cheap LightGBM regional forecast from the K nodes against the whole city's change, on
  the VALIDATION year 2024; 225 different sets per method (= greedy's exact need). The chosen set of each method then
  gets the full E14 broadcast and the E6 split-res box model, scored on test 2025-26. Search trace in `search_trace.csv`.
- **Rule (fixed before):** GA or PSO beats greedy by ≤ −0.2 % RMSE, CI below 0, seen AND unseen.
- **Result:**

| method | val fitness (2024) | test broadcast skill | box skill seen | unseen | % RMSE vs E14's random 10, seen / unseen |
|---|---|---|---|---|---|
| E14's random 10 (no search) | 26.91 | 24.50 | 17.28 | 19.42 | |
| random search (best of 225) | 27.66 | 24.46 | 17.09 | 19.20 | +0.24 / +0.28 |
| greedy | 27.81 | 24.97 | 17.15 | 19.33 | +0.16 / +0.11 |
| GA | **27.98** | 24.28 | 17.07 | 19.11 | +0.26 / +0.38 |
| PSO | 27.73 | 24.65 | 17.26 | 19.39 | +0.02 / +0.04 |
| all 27 nodes | 28.22 | 26.51 | 17.72 | 19.90 | |

- **Verdict:** **fails.** GA and PSO do not beat greedy (GA vs greedy +0.10 / +0.27 %, PSO −0.13 / −0.08 %, CIs
  include 0 or are above it), and **no search method beats the unsearched random 10 on test**. The search improves the
  2024 fitness (26.9 → 28.0) but that does not carry over to 2025-26: it fits the validation year.
- **What we learned:** with one airshed, WHICH 10 sites carry boxes hardly matters; HOW MANY matters (E14). The
  metaheuristic placement idea is a negative result, reported as such. Limitation: one search run per method.

### FINAL. The proposed box model in one run (data v2)

- **Kaggle:** `seikhsam/aqi-exp-final2` (T4 GPU, 3 seeds, 75 min). **Script:** `experiments/exp_final2.py`.
- **How:** 1 M windows; arms ctx, mem-lgb (E11's model), mem-stack (+ LightGBM stacked on the GNN, the GNN re-made on
  data v2), mem-stack-aug (+ fault-augmented training = the proposed model). Forecasts saved (`final_preds.npz`).
- **Pre-registered checks:** all three **pass**.

| arm | skill seen | unseen | % RMSE vs ctx, seen (CI) | unseen (CI) |
|---|---|---|---|---|
| ctx | 16.71 | 17.93 | | |
| mem-lgb | 19.55 | 21.51 | −2.95 (−3.26 to −2.64) | −3.89 (−4.43 to −3.36) |
| **mem-stack** | **20.15** | **22.22** | **−3.51 (−3.85 to −3.17)** | **−4.62 (−5.16 to −4.08)** |
| mem-stack-aug (proposed) | 19.78 | 21.95 | −3.08 (−3.47 to −2.69) | −4.30 (−4.82 to −3.79) |

- headline: mem-stack-aug vs ctx ≤ −3 % with CI < 0 on seen and unseen: **passes** (seen −3.08 %: just over the line).
- leak check: mem-lgb 19.55 / 21.51 vs E11 19.60 / 21.56 (data v1): **passes**: the gas leak did not change the results.
- source: mem-stack vs mem-lgb −0.58 % seen, −0.76 % unseen (CI < 0): **passes**.
- Fault training costs +0.45 % / +0.33 % RMSE on clean data (CI excludes 0) in exchange for the E13 robustness.

### ABLATION. Remove each component, and replace it with a placebo

- **Kaggle:** `seikhsam/aqi-exp-ablation` (T4 GPU, 11 arms × 3 seeds = 33 trainings, 173 min, data v2, 23 Nov).
  **Script:** `experiments/exp_ablation.py`. **Raw results:** `data/6_experiments/ablation/` (`results.csv` per arm and
  seed, `bootstrap.csv`, `verdict.csv`, the Kaggle log). Smoke test (2 epochs, meaningless): `ablation_smoke/`.
- **Question:** does EVERY component of the proposed box model really contribute, or is a gain just "more inputs /
  more parameters"?
- **How:** every arm uses the same 1 M training windows (except `-data`), the same seeds 0-2, the same test windows,
  the same regional forecast source (LightGBM stacked on the data-v2 GNN). Two tests per component:
  REMOVE it (`-X`), and replace it with a PLACEBO (`X-placebo`): the same number and kind of inputs with the WRONG
  information (another node, or one week earlier). Fault-augmented training is not ablated here (it is a robustness
  choice: E13, and FINAL mem-stack vs mem-stack-aug).
- **Rule (fixed in the script header before the run):** a component contributes if full beats `-X` with the 95 % CI
  of the RMSE change entirely below 0 on seen AND unseen stations, AND (memory, consensus, forecast) full also beats
  `X-placebo` the same way. Bonferroni (99.75 % CI, 10 comparisons) reported as well. Week-block paired bootstrap
  (4000 resamples) on the mean forecast of the 3 seeds.
- **Consistency check:** `full` here = `mem-stack` in FINAL: identical skill (20.149 / 22.224) in both runs, so the
  pipeline is deterministic.

**All arms (mean of 3 seeds):**

| arm | what it is | skill seen (± sd) | skill unseen (± sd) | direction acc. seen / unseen | category acc. seen / unseen |
|---|---|---|---|---|---|
| **full** | memory + consensus + regional forecast (LightGBM after GNN), residual output, 1 M windows | 20.15 ± 0.02 | 22.22 ± 0.06 | 72.7 / 73.9 % | 71.9 / 71.8 % |
| `-memory` | no node memory | 19.16 ± 0.02 | 21.22 ± 0.03 | 72.2 / 73.4 % | 71.5 / 71.5 % |
| `memory-placebo` | memory table of ANOTHER node (stations rolled by 7) | 19.12 ± 0.16 | 21.11 ± 0.09 | 72.1 / 73.3 % | 71.6 / 71.4 % |
| `-consensus` | no consensus filter | 20.04 ± 0.05 | 22.11 ± 0.16 | 72.6 / 73.9 % | 71.9 / 71.8 % |
| `consensus-placebo` | consensus level of ANOTHER node | 20.08 ± 0.03 | 22.22 ± 0.07 | 72.7 / 73.9 % | 71.9 / 71.8 % |
| `-forecast` | no regional forecast (level gaps only), no residual | 18.27 ± 0.15 | 19.70 ± 0.24 | 71.5 / 72.7 % | 71.4 / 71.0 % |
| `forecast-placebo` | regional forecast of one WEEK EARLIER | 16.90 ± 0.08 | 18.83 ± 0.02 | 70.9 / 72.2 % | 70.8 / 70.6 % |
| `-gnn` | regional forecast from LightGBM alone (old parallel design) | 19.55 ± 0.09 | 21.51 ± 0.04 | 72.3 / 73.6 % | 71.7 / 71.6 % |
| `-residual` | same inputs, plain output (no residual) | 19.53 ± 0.10 | 21.22 ± 0.21 | 72.5 / 73.6 % | 71.9 / 71.4 % |
| `-data` | trained on the 200 k windows | 19.64 ± 0.09 | 21.94 ± 0.16 | 72.4 / 73.7 % | 71.7 / 71.7 % |
| `ctx` | box alone (no network information) | 16.71 ± 0.16 | 17.93 ± 0.22 | 70.3 / 71.4 % | 70.9 / 70.4 % |

**Full vs every arm** (negative = full has the smaller error = the removed / faked part helps):

| full vs | seen: % RMSE (95 % CI) [Bonferroni 99.75 %] | unseen: % RMSE (95 % CI) [Bonferroni 99.75 %] |
|---|---|---|
| `-memory` | -1.02 (-1.19 to -0.85) [-1.26 to -0.79] | -1.05 (-1.26 to -0.83) [-1.34 to -0.76] |
| `memory-placebo` | -1.03 (-1.21 to -0.86) [-1.29 to -0.78] | -1.16 (-1.38 to -0.93) [-1.46 to -0.85] |
| `-consensus` | -0.16 (-0.26 to -0.07) [-0.29 to -0.04] | -0.15 (-0.28 to -0.03) [-0.33 to +0.03] |
| `consensus-placebo` | -0.08 (-0.13 to -0.03) [-0.15 to -0.01] | -0.01 (-0.10 to +0.09) [-0.14 to +0.12] |
| `-forecast` | -1.73 (-2.02 to -1.42) [-2.15 to -1.30] | -2.54 (-2.92 to -2.16) [-3.07 to -2.01] |
| `forecast-placebo` | -3.70 (-4.12 to -3.29) [-4.29 to -3.15] | -3.96 (-4.45 to -3.49) [-4.67 to -3.30] |
| `-gnn` | -0.58 (-0.81 to -0.37) [-0.88 to -0.29] | -0.76 (-1.02 to -0.50) [-1.11 to -0.41] |
| `-residual` | -0.42 (-0.62 to -0.21) [-0.70 to -0.14] | -0.93 (-1.26 to -0.63) [-1.40 to -0.49] |
| `-data` | -0.72 (-0.88 to -0.57) [-0.94 to -0.52] | -0.47 (-0.65 to -0.30) [-0.72 to -0.22] |
| `ctx` | -3.51 (-3.85 to -3.17) [-4.00 to -3.05] | -4.62 (-5.16 to -4.08) [-5.40 to -3.86] |

**Verdict (`verdict.csv`):**

| component | full beats removed | full beats placebo | survives Bonferroni | contributes |
|---|---|---|---|---|
| node memory | yes | yes | yes | **yes** |
| consensus filter | yes | **no** | **no** | **NO** |
| regional forecast | yes | yes | yes | **yes** |
| GNN in the cloud | yes | — | yes | **yes** |
| residual output | yes | — | yes | **yes** |
| 1 M training windows | yes | — | yes | **yes** |

- **What we learned:**
  1. **5 of 6 components really contribute**, all surviving the Bonferroni correction: regional forecast (largest:
     −1.7 / −2.5 %), node memory (−1.0 / −1.05 %), 1 M training windows (−0.7 / −0.5 %), the GNN in the cloud
     (−0.6 / −0.8 %), residual output (−0.4 / −0.9 %).
  2. **Node memory is node-specific information**, not extra capacity: another node's memory table is as useless as
     none (memory-placebo 19.12 / 21.11 vs -memory 19.16 / 21.22).
  3. **The consensus filter does NOT contribute once memory is there**: removing it costs only 0.16 %, and its placebo
     gets almost the same (unseen CI includes 0). Earlier (E6) the consensus filter alone was worth −0.9 % vs the box
     alone, so memory makes it redundant (both read the node's offset from the region).
  4. **A wrong broadcast is worse than none:** forecast-placebo 16.90 / 18.83 vs -forecast 18.27 / 19.70. This backs
     the E12 rule (use the box-alone model when the broadcast is not from the current hour).
- **Architecture decision: drop the consensus filter.** The deployed box model = `-consensus` arm (memory + regional
  forecast with residual output, 1 M windows), measured skill **20.04 seen / 22.11 unseen** (full with
  consensus: 20.15 / 22.22). Report this measured arm for the final design, not the full model. Not yet measured: the
  no-consensus model with fault training, and its bootstrap vs ctx (the ablation saved no forecasts; FINAL has
  mem-stack-aug vs ctx −3.08 % / −4.30 % with consensus).
- **Caveat (audit):** about 46 % of the node-memory signal comes from the simulator's sensor errors; the memory gain is
  proven in simulation and needs a real box to confirm its size.

### E15b. What the final model means in practice (no training)

- **Script:** `experiments/e15b_box.py` on `final2/final_preds.npz`. Outputs `final2/e15b_*.csv`.
- **Severe events (PM2.5 "Poor", seen):** onset recall at +3 h 0.46 (box alone 0.41, persistence 0); "is Poor" CSI
  0.78 (0.78, persistence 0.71). Similar on unseen stations.
- **Intervals:** split-conformal 10-90 % band (calibrated on 2024) covers 78 % on test (target 80 %), median width
  about 64 ug/m3.
- **Per station:** better at 25 of 27 seen and 5 of 5 unseen stations. **Sector 30 Faridabad is 49 % worse**: its true
  PM changes barely follow the city in the test years (correlation 0.11 vs ~0.4 typical; stuck readings 0.2 % → 4.9 %;
  60 % coverage). Already visible in 2024 (lowest correlation, 0.20). Lesson: the network design needs a per-node
  safeguard (fall back to the box-alone model at nodes that do not follow the region), decided on validation data.
- **Reconciliation:** −0.02 % / −0.03 % (kill threshold −0.2 %): **fails**, as expected (split-res already does it).

### E19. A per-node safeguard (no training)

- **Script:** `experiments/e19_fallback.py` on `final2/final_preds.npz` and the sensor grids.
- **Why:** E15b found one station (Sector 30 Faridabad) where the network model is 49 % worse, because its PM stopped
  following the city.
- **Rules (both decided on 2024 only):** A = a station keeps the proposed model only if it beat the box-alone model on
  its own 2024 windows (needs true PM at the node, i.e. a co-location period). B = a box falls back if, in 2024, the
  hourly change of its OWN SENSOR PM2.5 correlates with the regional sensor change less than half the median node
  (needs no true PM: a real box can do it, also at a new site).
- **Keep rule (fixed before looking at the test effect):** test RMSE vs the proposed model below 0 (CI < 0) on seen
  stations, and unseen not worse than +0.1 %.
- **Result:**

| rule | falls back at | % RMSE vs proposed, seen (CI) | unseen |
|---|---|---|---|
| A: validation check | Faridabad, Lodhi Road | −0.27 (−0.36 to −0.17) | 0.00 |
| **B: no-truth check** (limit 0.18) | **Faridabad only (all 3 units)** | **−0.32 (−0.40 to −0.24)** | 0.00 |

- **Verdict:** both pass; **B is better and deployable** (no reference instrument needed). Rule A also drops Lodhi
  Road, where the model was in fact 4 % better on test.
- **Honest caveat:** the IDEA of this safeguard came from seeing the Faridabad failure on test, so this is partly
  post-hoc, even though the rule and its threshold use 2024 data only and were not tuned. It needs confirmation on a
  failure case it has not seen (e.g. a real box, or a station added later).
- **What we learned:** every box should check, from its own sensor, whether it moves with the region; if not, it
  runs the box-alone model. Same idea as the E12 switch (for stale broadcasts), now for "this node is not like the city".

### E17. Is node memory an artefact of the simulator's humidity error?

- **Kaggle:** `samiulseikh/aqi-exp-humidity` (data v2) and `samseikh/aqi-exp-humidity` (humidity error off, dataset
  `samseikh/aqi-features-h0`), CPU, 3 seeds each. **Script:** `experiments/exp_humidity.py`; data built with
  `simulator.HUMIDITY_ERROR = 0` into `data/3_sensors_h0/`, `data/4_features_h0/` (deleted 25 Nov after E17; rebuild with HUMIDITY_ERROR = 0) (only ln_pm25, ln_pm10, aqi_now
  change; true PM, other sensors and all windows identical; the default knob value reproduces data v2 bit for bit).
- **Why:** the audit found ~46 % of the per-clock-hour offset pattern that memory learns comes from simulated sensor
  error, mostly humidity growth. Removing the humidity part halves the daily error pattern (0.113 → 0.064).
- **Arms:** ctx, split-res (no memory), mem, mem-placebo (another node's table); LightGBM broadcast; no consensus.
- **Rule (fixed before):** memory is real if, with the humidity error OFF, mem beats split-res by ≤ −0.3 % and beats
  mem-placebo, CIs below 0, seen and unseen.

| data | ctx | split-res | mem | mem-placebo | mem vs split-res, seen / unseen (CI) | mem vs placebo |
|---|---|---|---|---|---|---|
| humidity error normal | 15.97 / 17.44 | 17.72 / 19.90 | 18.80 / 20.94 | 17.71 / 19.81 | −1.28 (−1.47 to −1.08) / −1.24 (−1.53 to −0.95) | −1.28 / −1.35 |
| **humidity error off** | 16.26 / 17.69 | 18.04 / 20.44 | **19.33 / 21.58** | 18.11 / 20.38 | **−1.49 (−1.71 to −1.27) / −1.31 (−1.64 to −0.99)** | −1.41 / −1.41 |

- **Verdict:** **passes.** Without the humidity error the memory gain is slightly LARGER (ratio 1.16 seen / 1.06
  unseen), and the placebo still gains nothing. Node memory learns real, site-specific daily patterns of the CPCB
  data, not the simulator's humidity error. (Other simulated errors remain; a real box is still the final proof.)

### E18. Vertical dilution: the mixing height in the cloud broadcast

- **Kaggle:** `seikhsam/aqi-exp-blh` (CPU, 3 seeds, 185 min). **Scripts:** `experiments/build_blh.py`, `experiments/exp_blh.py`.
- **Physics:** urban box model dC/dt = S/H − (U/L)(C − C_b) − (1/H)(dH/dt)(C − C_top); H = ERA5 boundary-layer height
  at the midpoint of IST hour t (no future), regional mean; ventilation coefficient H·U. Open-Meteo has no ERA5 H for
  Jan-Jun 2024 (validation only; filled with the usual value). H is ~70 m at night, > 1000 m in the afternoon, and
  ln PM2.5 correlates −0.43 with ln H.
- **Arms:** stack (E11b broadcast), stack+prior (usual daily change of ln H), stack+H+prior, placebo (H one week earlier).
- **Rule (fixed before):** stack+H+prior beats stack by ≤ −0.3 % and beats the placebo, CIs below 0, seen and unseen.

| arm | regional skill | box skill seen | unseen | vs stack, seen (CI) | unseen (CI) |
|---|---|---|---|---|---|
| stack | 31.21 | 18.37 | 20.60 | | |
| stack+prior | 31.15 | 18.35 | 20.58 | +0.01 (−0.03 to +0.05) | +0.01 (−0.04 to +0.05) |
| **stack+H+prior** | 31.49 | 18.43 | 20.72 | **−0.08 (−0.13 to −0.04)** | **−0.16 (−0.22 to −0.10)** |
| placebo | 31.20 | 18.35 | 20.58 | +0.01 | +0.02 |

- **Verdict:** **fails** the pre-set size: the mixing height carries real, time-specific information (it beats its
  placebo, CIs below 0), but only −0.08 % / −0.16 %, far below −0.3 %. Not added to architecture v4 (it would need a
  live weather-model feed in the cloud for almost nothing). The daily dilution SHAPE alone (prior) adds nothing.
- **What we learned:** the cloud GNN already captures vertical dilution through the sensors and the clock. Together
  with E1 (transport) this is a clean negative: explicit atmospheric physics adds little at 1-3 h in this basin.

### E20. A physics engine on the box (thermodynamics + stability from its own sensors)

- **Kaggle:** `seikhsam/aqi-exp-physics` (CPU, 3 seeds, data v2). **Script:** `experiments/exp_physics.py`.
- **Physics (own fixed sensors only: HDC1080, fans, BH1750):** NH4NO3 equilibrium ln Kp(T) = 118.87 − 24084/T −
  6.025 ln T (ppb², 43 at 25 °C) and deliquescence ln DRH = 723.7/T + 1.6954 (62 % at 25 °C) (both TODO_VERIFY against
  Seinfeld & Pandis); RH − DRH; the usual change of ln Kp to t+1..3 (evening cooling → particles form); Pasquill-Gifford
  class (fan wind speed + light; F at night, A-B at midday); cooling rate over 1 h / 3 h; 24 h temperature range.
  9 features; placebo = the same features one week earlier. Literature: Delhi winter PM is largely secondary NH4Cl /
  NH4NO3 (Acharja 2023); inversions coincide with most PM episodes (Yin 2026).
- **Arms:** ctx / ctx+phys / ctx+phys-placebo and net (stacked GNN broadcast + memory, no consensus) / net+phys /
  net+phys-placebo; 200 k windows. **Rule (fixed before):** +phys beats the model without it by ≤ −0.3 % and beats
  its placebo, CIs below 0, seen and unseen.

| arm | seen | unseen | +phys vs without, seen / unseen (CI) |
|---|---|---|---|
| ctx | 15.97 | 17.44 | |
| ctx+phys | 15.96 | 17.45 | +0.13 (+0.03 to +0.23) / +0.09 (−0.07 to +0.25) |
| net | 19.58 | 21.80 | |
| net+phys | 19.57 | 21.83 | −0.01 (−0.07 to +0.04) / −0.07 (−0.14 to +0.00) |

- **Verdict:** **fails** for both models; the placebo does as well. Not in architecture v4.
- **What we learned:** the small box model already extracts the temperature, humidity and stability effects from its
  raw 24 h sensor window; writing the physics down explicitly adds nothing. With E1 (transport), E18 (mixing height)
  this completes a placebo-controlled negative: explicit atmospheric physics adds nothing measurable at 1-3 h here.
  Side result: `net` (= v4's box design without fault training, 200 k windows) beats the box alone by −3.68 % / −4.66 %.

### V5-FINAL. Architecture v5 end to end on the full training data

- **Kaggle:** stage 1 `seikhsam/aqi-exp-v5cloud` (GNN from scratch, 26 min, personal forecasts out-of-fold, weights
  `cloud_gnn_T1_final.pt`, 197 511 parameters; personal forecasts bit-identical to idea 20), stage 2
  `seikhsam/aqi-exp-v5final` (240 min). **Scripts:** `experiments/exp_v5cloud.py`, `experiments/exp_v5final.py`.
- **How:** ALL 2.59 M training windows (27 stations, 2018-23; clean + fault-augmented copies), 2024 for early stopping,
  3 seeds per arm, test 2025 - Sep 2026 at 27 seen and 5 unseen stations; v4 in the same run.
- **Pre-registered checks:** headline v5 vs ctx ≤ −5 % (CI < 0, seen and unseen) **passes**; v5 beats v4 (CI < 0)
  **passes**; fallback ctx-aug within +0.5 % of ctx **passes**.
- **Reproducibility:** ctx and v4 reproduce V4-FINAL exactly (16.83 / 18.10 and 19.97 / 21.99).

| arm | skill seen (± sd) | unseen (± sd) | 3-model ensemble | direction acc. | % RMSE vs ctx, seen (CI) | unseen (CI) |
|---|---|---|---|---|---|---|
| ctx (box alone) | 16.83 ± 0.07 | 18.10 ± 0.27 | 17.91 / 19.20 | 70.5 / 71.6 % | | |
| ctx-aug (v5 fallback) | 17.01 ± 0.05 | 18.44 ± 0.02 | 18.01 / 19.47 | 70.5 / 71.7 % | −0.13 | −0.34 |
| v4 | 19.97 ± 0.12 | 21.99 ± 0.24 | 20.60 / 22.64 | 72.7 / 74.0 % | −3.27 (−3.65 to −2.90) | −4.27 (−4.82 to −3.74) |
| v5-clean | 22.90 ± 0.07 | 23.77 ± 0.13 | 23.18 / 24.06 | 74.5 / 74.9 % | | |
| **v5** | **23.10 ± 0.04** | **23.90 ± 0.10** | **23.32 / 24.12** | **74.6 / 75.1 %** | **−6.59 (−7.05 to −6.15)** | **−6.09 (−6.64 to −5.56)** |

v5 vs v4: −3.43 % seen (CI −3.78 to −3.09), −1.91 % unseen (CI −2.31 to −1.50). Fault training is free here
(v5 vs v5-clean −0.18 / −0.08 %).

- **In µg/m³ (PM2.5, ensemble forecasts, true current PM as base):** +1 h RMSE 19.1 (persistence 22.9), MAE 11.2,
  R² 0.944 seen / 0.951 unseen; +3 h RMSE 30.8 (persistence 44.0), R² 0.856 / 0.867.
- **Severe events (PM2.5 "Poor" onsets, +3 h):** recall 0.53 seen / 0.54 unseen (fallback 0.41 / 0.44, persistence 0),
  precision 0.66 / 0.70; "is Poor+" CSI-type scores ≥ the fallback at every lead time.
- **Intervals:** split-conformal 10-90 % band covers 78.2 % / 77.5 % (target 80 %), median width ~61 µg/m³.
- **Per station:** better than the fallback at 25 / 27 seen and 5 / 5 unseen stations; worst station Sector 30 Faridabad
  +12.4 % (with v4's city broadcast it was +49 %). Self-check rule B flags only Faridabad: −0.08 % seen, unseen unchanged.
- **Reconciliation:** nothing (lam = 0).
- **What we learned:** the personal forecast holds up on the full data: v5 roughly doubles v4's gain over the box
  alone and improves every metric (skill, direction, category, onset warnings, worst station). Deployable models
  exported: `v5.tflite` (15 750 parameters, 83 KB), `ctx-aug.tflite` (14 790, 78 KB), plus the GNN weights.

---

## 5. What we know now (the learnings in one place)

1. **The network is the information, not the physics.** Seeing other nodes is worth −2.6 % for the cloud graph model; wind
   direction and ADR physics add nothing measurable at 1-6 h in Delhi (placebo-controlled).
2. **Delhi is one airshed** at this spacing: one cluster of 28 stations; per-cluster context = city-wide context.
3. **Cloud matching can't carry network knowledge into a box that can't see the network** (v1: +0.9 skill only).
   Sending the network's summary as a few bytes works much better (E6: +1.7 seen, +2.4 unseen).
4. **The box's job is the local difference.** The best box model stacks: cloud regional forecast (split-res) +
   consensus level + **node memory**. Skill on the same test windows:

| box model | skill seen | skill unseen |
|---|---|---|
| ctx (box alone) | 16.01 | 17.48 |
| + regional broadcast, residual (split-res, E6) | 17.73 | 19.92 |
| + consensus filter (b0, E8) | 17.97 | 20.29 |
| **+ node memory (mem, E8)** | **18.90** | **21.06** |

   From box alone to mem: about −3.4 % RMSE seen and −4.3 % unseen (derived from the skills on the same test windows;
   no direct bootstrap of mem vs ctx yet). Direction accuracy 69.8 % → 71.9 %.
5. **Data before size:** 5× more training windows gives −1.06 %; double width gives nothing (E10). This was not yet
   applied to the split / memory models, so the stack above should grow further.
6. **Messaging:** disagreement-triggered sending is near the best achievable (E7); 4-6 messages per day already give
   most of the benefit.
7. **Stale forecasts:** re-base on the forecast's own path, never on the box's sensor (E4).
8. **Robustness has a price (E9):** training one model for every broadcast age makes it weak when fresh, and the
   residual output makes a missing broadcast harmful. The "no-regret" claim is only proven for the 1-byte level (E5).
9. **What does not help:** custom trend / AQI losses, fuzzy gate (= ctx), weather on the box, online blend weights,
   learned send rule, spatial-state matching.
10. **Hardware:** fans and MQ-7 earn their place; MQ-135 adds ~0 for ~0.8 W (simulated; TODO_VERIFY power).

---

## 6. Novelty to include (ranked)

| rank | claim | evidence | how to word it |
|---|---|---|---|
| 1 | **Split cloud-edge forecaster** for low-cost AQI nodes: the cloud forecasts the shared regional change from all nodes (6-8 bytes), the MCU model predicts only the local difference | E6: −1.58 % (CI −1.90 to −1.27); unseen 17.5 → 19.9 | main contribution |
| 2 | **Node memory**: a per-clock-hour table of the node's offset from the broadcast, placebo-controlled | E8: −1.09 % seen / −0.89 % unseen on top of split + consensus; placebo gets ~1/6 | supporting component; "the node remembers its own habits" |
| 3 | **Bandwidth-accuracy curve** with event-triggered personal forecasts (box model twin + token bucket), and the proof that a learned rule cannot beat the simple one | E4 + E7 | supporting; negative result included |
| 4 | **The price of robustness**: staleness training vs fresh accuracy; residual output and missing broadcasts | E5 vs E9 | design lesson (after the E11 fix is tested, it becomes "how to make it no-regret") |
| 5 | **Placebo-controlled negative results**: wind direction (180° rotation, measured vs ERA5), ADR, spatial-state matching, custom losses | E1, E2, v1, E6 | honest negative results section |
| 6 | **Sensor value per watt** (exhaustive 128-subset Pareto) | E2 | design rule for the node |
| 7 | Path re-basing for stale forecasts | E4 | small design rule |

**Do not claim:** "first" anything before the literature check; global + local residual forecasting in general
(hierarchical forecasting / MOS exist); dual prediction, send-on-delta, consensus, gossip, token bucket as
inventions (we apply and measure them); "no-regret" for the full split model (E9 shows the opposite so far).

**Paper sentence (updated):** *"A split cloud-edge forecaster: the cloud uses all nodes to predict the shared
regional change in a few bytes, the on-device model predicts only the local difference using a small memory of the
node's own daily habits. On simulated nodes this improves the on-device forecast by about 3.4 % RMSE at known sites
and 4.3 % at new sites, and a disagreement-triggered personal forecast recovers two thirds of the full cloud model's
gain at one fifth of the messages."*

---

## 7. What to run next (kill thresholds fixed now)

**Status 23 Nov:** E11-E14, E11a/b, E15a, E16 and the E2 rerun done (section 4). Running: the graph model's regional
forecast on data v2 (`seikhsam/aqi-exp-gnnreg`), then the FINAL combined run (`exp_final2.py`): 1 M windows, memory +
consensus, LightGBM stacked on the GNN, fault-augmented training; arms ctx / mem-lgb / mem-stack / mem-stack-aug;
pre-registered: mem-stack-aug vs ctx <= -3 % (CI < 0, seen and unseen), mem-lgb within 0.3 skill of E11 (leak-fix
check), mem-stack beats mem-lgb. It saves its forecasts; E15b (`e15b_box.py`) then gives box severe-event scores,
conformal 10-90 % intervals, per-station results and reconciliation. E15b needs saved box forecasts: it is part of the final combined run (after E11b).
Not done inside the runs: E11 "mem + cloud-matching targets", E13 virtual-sensor fallback, E14 several subsets per K.

| step | experiment | why | cost | keep it if |
|---|---|---|---|---|
| **E11** | **Final combined model on 1 M windows**: ctx vs split-res vs b0 vs mem, all trained on 1 M windows, 3 seeds; plus mem + cloud-matching targets | turns E6 + E8 + E10 into one clean headline table with a direct mem-vs-ctx bootstrap | 1 GPU run (~3-4 h) | mem beats ctx by ≥ 3 % with CI excluding 0 on seen and unseen |
| **E12** | **Two models on the box** (fixes E9): fresh-trained mem model when the broadcast is ≤ 1 h old, ctx box model otherwise; vs one model trained with mostly-fresh ages (70 % fresh, 15 % 1-2 h, 15 % missing) | make the split design truly no-regret without losing the fresh gain | 1 CPU run (~3 h) | fresh within 0.2 % of the fresh-only model AND missing within +0.1 % of ctx |
| E13 | **Fault robustness** (idea 14): stuck / spike / +30 % drift / dead PM sensor for 6 h, 24 h, 7 d; ctx vs mem vs mem with fault augmentation; virtual-sensor fallback for a dead sensor | new robustness claim; memory and consensus use the box's own PM, so faults matter more now | 1 CPU run | mem loses less skill than ctx under faults |
| E14 | **Node-count test**: broadcast built from 5, 10, 15, 27 nodes | how many nodes a city needs; supports "the nodes are essential" | 1 CPU run | at 10 nodes ≥ half of the full gain |
| E15 | Severe-event and interval metrics (idea 16) and forecast reconciliation (idea 7) | comparability with published tables; no training | < 1 h | (reporting) |
| later | Wind crossover horizon (idea 15, GPU 6-10 h); sub-hourly statistics (idea 9, needs 15-min data); real-box co-location | turn the wind negative into a horizon finding; real-world proof | | |

---

## 8. Caveats

- Simulated sensors decide how informative each sensor and each node is. Everything needs real-box confirmation.
- The cloud graph model is a hindcast (ERA5 actual future weather). Live forecasts will be ~1 point worse (up to 3 at +6 h).
- E7 was fitted and scored inside the test period (first half / second half), because no 2024 forecasts were saved.
- Skills in Section 5 item 4 come from two runs (E6 and E8) on the same test windows; the derived −3.4 % / −4.3 %
  has no bootstrap CI. E11 (1 M windows) now gives the direct one: mem vs ctx −2.91 % seen, −3.85 % unseen.
- Two written kill rules were too weak (found when reading the results, rules NOT changed): E12's rule did not check
  age 1 h (switch1 passes it but is worse than ctx there); E13's mean over faults is dominated by the dead sensor.
- E13 does not re-run the cloud regional forecast with the faulty node in it (one bad node of 27).
- E10 used 2 seeds, the rest 3.
- Citations outside `docs/papers/` are from memory and must be checked before use.
