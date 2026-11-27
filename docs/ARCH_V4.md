# Architecture v4: a node-network AQI forecaster for Delhi

**Cloud graph model → LightGBM after it → regional broadcast → on-device local model with node memory and two
safety switches**

> **Superseded by `docs/ARCH_V5.md` (25 Nov: the cloud sends each box its own forecast).** Kept for its evidence; v4 is the comparison arm in V5-FINAL.

Version 4, frozen 23 Nov 2026. Replaces `docs/ARCH_V3.md` (kept for history; it still has the hardware details, the
tensor shapes and the glossary, which did not change). Every claim below points to an experiment in
`docs/EXPERIMENTS.md`, where all tables, confidence intervals and Kaggle notebooks are.

> **Status.** All numbers come from **simulated sensor boxes** (`simulator.py`, data v2 = leak-fixed) driven by real
> CPCB station data (2018 - Sep 2026) and real ERA5 weather. Train 2018-23 (27 stations), validation 2024, test
> 2025 - Sep 2026; 5 hold-out stations never trained on ("unseen" = a new site). No real box is deployed yet. The
> headline numbers of exactly this design come from the run **V4-FINAL** (`exp_v4cloud.py` → `exp_v4final.py`).

## What changed from v3 to v4 (and why)

| part | v3 (17 Nov) | v4 (23 Nov) | evidence |
|---|---|---|---|
| regional forecaster in the cloud | LightGBM **beside** the graph model | LightGBM **after** the graph model (stacked on its regional forecast) | E11b: −0.87 % / −0.95 % RMSE vs beside; ABLATION "-gnn": −0.58 / −0.76 % |
| consensus filter on the box | used | **dropped** | ABLATION: adds only what a placebo adds once memory is there |
| node memory | used | kept, **verified not to be a simulator artefact** | ABLATION −1.0 %; E17: gain even slightly larger without the simulated humidity error |
| stale / missing broadcast | one model, planned fix | **two models on the box**: network model only while the broadcast is from the current hour, otherwise the box-alone model | E12 (switch0): never worse than box alone |
| node that does not follow the region | not handled | **self-check** on the box's own sensor; falls back to the box-alone model | E19 rule B: −0.32 %, unseen unchanged |
| faulty PM sensor | not handled | **fault-augmented training** (stuck, drift, spike, dead) of both box models | E13: dead-sensor loss 8-18 instead of 128-435 skill points; costs ~0.4 % on clean data (FINAL) |
| training data of the box | 200 k - 1 M windows | **all 2.59 M** training windows | E10, ABLATION "-data" |
| cloud graph model | hindcast with ERA5 actual future weather | **fair**: weather of hour t only | E11b: the future weather does not help the box anyway |

## 0. The idea in one minute

- Low-cost boxes (ESP32 + a fixed sensor pool) around Delhi each forecast how PM2.5 and PM10 change over the next
  1, 2, 3 hours, on the device.
- Delhi in winter behaves like one well-mixed chamber: most of an hour-to-hour change is shared by the whole city.
  One box cannot see that shared part; the network of boxes can.
- So the **cloud** collects all boxes' sensor readings, forecasts the **city-wide change** (graph model, then
  LightGBM), and broadcasts it in a few bytes. Each **box** predicts only its **local difference**, helped by a small
  memory of its own daily habits ("at 20:00 I usually run 0.2 above the city").
- When the broadcast is late or the box does not behave like the city, the box uses its own **box-alone model**.

## 1. The system

```
                 ┌──────────────────────────────── CLOUD (every hour) ────────────────────────────────┐
 all boxes' ───► │ graph model T1 (GNN: graph of all nodes + distance prior, weather of hour t only)   │
 sensor data     │        │ its regional +1..+3 h forecast (mean over the nodes, 6 numbers)            │
                 │        ▼                                                                           │
                 │ LightGBM ("stack"): regional sensor means + their lags + weather now + clock        │
                 │                     + the graph model's 6 numbers  →  regional forecast R̂ (6 numbers) │
                 └────────────────────────────── broadcast: R̂ (6 B) + regional level R (2 B) + seq ───┘
                                                         │
                 ┌──────────────────────────────── BOX (ESP32, every hour) ───────────────────────────┐
 own sensors ──► │ 24 h window (23 features) + ctx ─┐                                                   │
                 │ node memory (48-number table) ───┼─► GDC-CNN ─► local correction ─► + R̂ = forecast   │
                 │ level gaps R − own ──────────────┘      (network model, ~15 k parameters)            │
                 │                                                                                      │
                 │ box-alone model (same GDC-CNN + ctx, no network inputs)  ◄── used when:              │
                 │   1. the broadcast is not from the current hour (late, lost, cloud down)   [E12]     │
                 │   2. the self-check says this node does not move with the region           [E19]     │
                 └──────────────────────────────────────────────────────────────────────────────────────┘
```

## 2. The cloud side

- **Graph model T1** (`notebooks/04_train.ipynb` Part A, run by `exp_gnnreg.py` / `exp_v4cloud.py`): graph over all
  training nodes with a distance prior; no wind prior, no transport (ADR) block, no future weather (all tested, none
  helps at 1-3 h: E1, v1 H2, E11b). Its output used here: the mean over the nodes of its +1..+3 h forecasts.
- **LightGBM stacked after it** (`exp_final2.py` cell STACK): one model per output (PM2.5 / PM10 × +1, +2, +3 h);
  features = regional means of the boxes' own sensors (now, lags 1-23 h, 1 h / 3 h changes), ERA5 weather of hour t,
  clock, and the graph model's 6 numbers. Regional skill 31.5 (LightGBM alone 26.5, graph alone 30.6; E11b).
- **Out-of-fold everywhere:** for the training years, the graph model and LightGBM forecasts come from models that
  did not see that block of hours (3 folds, ± 30 h gap, overlap asserted 0), so the box is never trained on a forecast
  that saw its own answer.
- **Broadcast:** 6 regional forecasts + the regional level of PM2.5 and PM10 (8 bytes) + a sequence byte, every hour.

## 3. The box side

- **Inputs:** its own 24-hour window of 23 sensor features (PMS7003, HDC1080, BMP280, 2 fans, rain plate, BH1750,
  MQ-7, MQ-135, SGP41, clock), the current-hour context (ctx), and from the broadcast: R̂ × 3 and the gaps
  R − own (PM2.5, PM10).
- **Node memory** (`exp_memory.py`): for every clock hour, an EWMA (half-life 10 days) of the box's own offset from
  the regional level, kept in flash (24 hours × 2 pollutants). Features: "surprise" (offset now − usual offset now)
  and "profile" (usual offset at t+h − usual offset now, h = 1..3). The entry used for t+h was last updated at t+h−24:
  no future.
- **Network model:** GDC-CNN (3 gated depthwise-conv blocks, width 32) + side inputs; **residual output**: forecast =
  R̂ + learned local correction. About 15 k parameters, TFLite FP32 (exported by V4-FINAL).
- **Box-alone model:** the same GDC-CNN with ctx only. It is also the reference "box alone" in every experiment.
- **Fault-augmented training** (both models): during training, the PM channels of random 48 h episodes are stuck,
  drifted (+30 %), spiked (5×) or dead (E13 recipe).
- **Safety switch 1, stale broadcast (E12):** use the network model only while the last broadcast is from the current
  hour; otherwise the box-alone model. At 1 h old the network model is already worse than the box alone.
- **Safety switch 2, self-check (E19 rule B):** over its first weeks (in the experiments: the 2024 validation year),
  the box computes the correlation between the hourly change of its own sensor PM2.5 and the change of the broadcast
  regional level R. If it is below half the median of the network (0.18 in the simulation), the box uses the
  box-alone model. Needs no reference instrument. In the experiments it flags only Sector 30 Faridabad.

## 4. Training (in order: cloud first, then box)

1. **Cloud graph model** on the training years (27 stations): 3 fold models + 1 final model (`exp_v4cloud.py`).
2. **LightGBM after it**, out-of-fold by year blocks (2018-19, 2020-21, 2022-23) + 1 final model.
3. **Box models** on all 2.59 M training windows (27 stations, 2018-23), clean + fault-augmented copies; validation
   2024 for early stopping; 3 seeds (`exp_v4final.py`).
4. **Evaluation** on 2025 - Sep 2026 at the 27 seen and the 5 unseen stations; week-block paired bootstrap; both safety
   switches; per-station results; severe-event scores and conformal 10-90 % intervals (`e15b_box.py`, `e19_fallback.py`).
5. **Deployment** (after the paper numbers are frozen): retrain once on all years.

The cloud and the box are trained in order, not as one network: they are different devices that exchange ~9 bytes,
and v1 showed that making the box copy the cloud's internal states hurts.

## 5. Evidence for every part (simulated boxes, data v2 unless noted)

| part | test | effect (seen / unseen) | placebo |
|---|---|---|---|
| regional forecast (broadcast) | ABLATION -forecast | −1.73 / −2.54 % | week-old forecast: worse than none |
| graph model under LightGBM | ABLATION -gnn, E11b | −0.58 / −0.76 % | GNN forecast one week earlier: worse than none (E11b) |
| node memory | ABLATION -memory, E17 | −1.02 / −1.05 %; −1.49 / −1.31 % without humidity error | another node's table: no gain |
| residual output | ABLATION -residual | −0.42 / −0.93 % | |
| all training windows | ABLATION -data, E10 | −0.72 / −0.47 % (1 M vs 200 k) | |
| fault training | E13, FINAL | robust to dead / spike / stuck / drift; +0.45 / +0.33 % on clean data | |
| two-model switch | E12 | full fresh gain, never worse than box alone | |
| self-check | E19 | −0.32 % seen, unseen unchanged | |
| whole network model vs box alone | FINAL (1 M windows, with consensus) | −3.08 % / −4.30 % (fault-trained); V4-FINAL pending | |

All rules were written in the script headers before the runs; ABLATION results survive a Bonferroni correction.

## 6. Tested and NOT in v4 (negative results, report them)

| idea | result | experiment |
|---|---|---|
| wind direction, measured or ERA5, in the graph | = its 180° placebo | E1, v1 |
| advection-diffusion-reaction (transport physics) block | +0.2 skill, noise level | v1 H2 |
| mixing height (vertical dilution) in the cloud | real but tiny: −0.08 / −0.16 % (needed −0.3 %) | E18 |
| box physics engine (NH4NO3 thermodynamics, Pasquill stability) | ≈ its placebo (−0.07 to +0.13 %) | E20 |
| consensus filter (with memory present) | ≈ its placebo | ABLATION |
| one model trained for every broadcast age | weak when fresh, hurt by a missing broadcast | E9, E12 |
| GA / PSO node placement | no method beats a random 10 on test | E16 |
| learned send rule | ≈ the simple disagreement rule | E7 |
| forecast reconciliation | −0.02 % | E15b |
| copying the cloud model's internal states into the box | hurts | v1 H4 |

Why explicit atmospheric physics does not help here: at 1-3 h, Delhi's winter air (1-3 m/s) moves 4-11 km per hour
inside one well-mixed basin; the graph model already sees the shared change and the daily dilution cycle through the
sensors and the clock. Physics is expected to matter at longer horizons and with upwind nodes outside the city
(`docs/NOVELTY_IDEAS.md` ideas 15 and 19).

## 7. Legitimacy checks

- True PM is a target only; every gap fill looks backwards; cloud forecasts are out-of-fold (overlap asserted 0).
- Data v2 fixed a small leak in the simulator's gas gap filling; the E11 headline was re-measured and unchanged.
- Placebos for every network input lose the gain; reference arms reproduce exactly across runs.
- Node memory survives removing the simulator's humidity error (E17).
- Caveats: simulated sensors; one city; the same test period was used for many decisions; only 5 unseen stations;
  the self-check idea came from seeing one failing station (partly post-hoc). A real box next to a CPCB station is
  the final proof.

## 8. Where everything is

`experiments/exp_v4cloud.py`, `experiments/exp_v4final.py` (V4-FINAL), `docs/EXPERIMENTS.md` (every experiment),
`docs/HANDOFF.md` (status and how to run things), `simulator.py` + notebooks 01-04 (data, simulator, features,
training cells), `firmware/aqi_node/` (ESP32 sketch; the v4 inputs, memory and switches are not in the firmware yet).
