# Architecture v5: a node-network AQI forecaster for Delhi

**Cloud graph model → a personal forecast for every box → on-device correction with node memory, an ensemble and two
safety switches**

Version 5, 25 Nov 2026. Replaces `docs/ARCH_V4.md` (kept: v4's evidence still holds and v4 is the comparison arm). The
hardware, tensor shapes and glossary are unchanged (`docs/ARCH_V3.md`). Every claim points to an experiment in
`docs/EXPERIMENTS.md`.

> **Status.** All numbers come from **simulated sensor boxes** (`simulator.py`, data v2 = leak-fixed) driven by real
> CPCB data (2018 - Sep 2026) and real ERA5 weather. Train 2018-23 (27 stations), validation 2024, test 2025 - Sep 2026;
> 5 hold-out stations never trained on ("unseen" = a new site). No real box is deployed yet. The headline numbers of
> exactly this design come from **V5-FINAL** (`exp_v5cloud.py` → `exp_v5final.py`, all 2.59 M training windows).

## What changed from v4 to v5 (and why)

| part | v4 (23 Nov) | v5 (25 Nov) | evidence |
|---|---|---|---|
| what the cloud sends | one **city-wide** forecast (LightGBM after the GNN) to every box | each box gets **its own** forecast: the GNN's forecast for that node (6 bytes) + the regional level (2 bytes) | idea 20: −3.74 % / −2.00 % RMSE vs v4; −7.3 % / −6.6 % vs the box alone |
| LightGBM after the GNN | needed for the city broadcast | **not needed** (the GNN's per-node forecast replaces it) | idea 20: personal ≈ personal+regional |
| on the box | 1 model + fallback | **3-model ensemble** (mean of 3 seeds) + fallback | idea 24: +0.6 skill (v4), +1.0 (fallback) |
| everything else | memory, residual output, fault training, two switches, all windows | unchanged | ABLATION, E12, E13, E19, V4-FINAL |

## 0. The idea in one minute

- Low-cost boxes (ESP32 + a fixed sensor pool) forecast how PM2.5 and PM10 change over the next 1, 2, 3 hours.
- The **cloud** sees every box's sensors. Its graph model forecasts **each box's own location**, using all the others
  (in winter Delhi is one well-mixed basin, so the network knows most of what is coming). Each box receives its own
  6-byte forecast every hour.
- The **box** corrects that forecast with what only it has: its freshest readings (the cloud forecasts from the last
  upload) and a small memory of its own daily habits. A local event (a fire next to the box) shows up in its own
  sensors first; the box reacts before the cloud knows.
- When the forecast is late or the box does not behave like the network, the box runs its own **box-alone model**.

## 1. The system

```
                 ┌───────────────────────────────── CLOUD (every hour) ─────────────────────────────────┐
 all boxes' ───► │ graph model T1 (GNN over all nodes, distance prior, weather of hour t only)          │
 sensor data     │   → for EVERY box i: its own +1..+3 h forecast P_i (PM2.5, PM10)                      │
                 │   → regional level R (mean of the boxes' own PM readings)                            │
                 └──────────── to box i: P_i (6 B) + R (2 B) + sequence byte  (unicast, ~9 B / box / h) ──┘
                                                         │
                 ┌───────────────────────────────── BOX i (ESP32, every hour) ──────────────────────────┐
 own sensors ──► │ 24 h window (23 features) + ctx ─┐                                                    │
                 │ node memory (48-number table) ───┼─► 3 × GDC-CNN (~15.7 k parameters each) ─► mean   │
                 │ P_i × 3, level gaps R − own ─────┘        = local correction  →  forecast = P_i + correction │
                 │                                                                                       │
                 │ box-alone model (3 × GDC-CNN + ctx, no network inputs)  ◄── used when:                 │
                 │   1. the forecast is not from the current hour (late, lost, cloud down)      [E12]     │
                 │   2. the self-check says this node does not move with the region            [E19]     │
                 └───────────────────────────────────────────────────────────────────────────────────────┘
```

## 2. The cloud side

- **Graph model T1** (`notebooks/04_train.ipynb` Part A; run by `exp_v5cloud.py`): a graph over all nodes with a
  distance prior; no wind prior, no transport (ADR) block, no future weather, no mixing height (all tested, none helps at
  1-3 h: E1, v1 H2, E11b, E18). 64-wide, 2 layers; light training schedule (a longer one is worse: idea 25).
- **Personal forecast** P_i: the graph model's own +1..+3 h forecast for node i (`station_forecast`). For a NEW box,
  the node is simply added to the graph; its sensor data is an input, its true PM never is.
- **Out-of-fold everywhere:** in the training years the forecasts come from models that did not see that block of
  hours (3 folds, ± 30 h gap, overlap asserted 0), so the box never trains on a forecast that saw its own answer.
- **Message:** P_i (6 bytes) + R (2 bytes) + a sequence byte, every hour, to each box separately (~9 bytes per box per
  hour; v4 sent one shared 9-byte broadcast). A learned message was tested and is not better (idea 21).

## 3. The box side

- **Inputs:** its own 24-hour window of 23 sensor features (PMS7003, HDC1080, BMP280, 2 fans, rain plate, BH1750,
  MQ-7, MQ-135, SGP41, clock), the current-hour context, its node memory, and from the cloud P_i × 3 and the level gaps
  R − own (PM2.5, PM10). A 48 h window does not help (idea 26).
- **Node memory:** for every clock hour, an EWMA (half-life 10 days) of the box's offset from R, kept in flash (24 × 2
  numbers); features "surprise" and "profile". Real, node-specific information (ABLATION placebo; E17: survives
  removing the simulated humidity error). Richer tables (weekday, wind sector) add nothing (idea 22).
- **Network model:** GDC-CNN (3 gated depthwise-conv blocks, width 32) + side inputs; residual output: forecast =
  P_i + learned correction. ~15.7 k parameters, TFLite FP32 (~84 KB). **3 seeds averaged** on the box.
- **Box-alone model:** the same GDC-CNN with ctx only (~14.8 k parameters, ~78 KB), also an ensemble of 3.
- **Fault-augmented training** of both (stuck, drift +30 %, 5× spikes, dead PM sensor; E13).
- **Safety switch 1 (E12):** use the network model only while the cloud's forecast is from the current hour.
- **Safety switch 2 (E19 rule B):** over its first weeks, the box correlates the hourly change of its own sensor PM2.5
  with the change of R; below half the network median (0.18 in the simulation) it uses the box-alone model. No
  reference instrument needed. (In the experiments it flags only Sector 30 Faridabad; partly post-hoc.)
- On-device online adaptation was tested and is not worth it: the node memory already does it (idea 23).

## 4. Training (in order: cloud first, then box)

1. **Cloud graph model** on the training years (27 stations): 3 fold models + 1 final model → personal forecasts
   (out-of-fold) for every box and hour, and the trained weights (`exp_v5cloud.py`).
2. **Box models** (network model and box-alone model), each clean and fault-augmented, on ALL 2.59 M training windows,
   3 seeds; 2024 for early stopping (`exp_v5final.py`; batches fed from memory, Keras cleared after every model).
3. **Evaluation** on 2025 - Sep 2026 at 27 seen and 5 unseen stations; v4 in the same run; ensembles; week-block
   paired bootstrap; per-station, severe events, conformal intervals and the self-check on the saved forecasts
   (`e15b_box.py`, `e19_fallback.py`).
4. **Deployment** (after the paper numbers are frozen): retrain once on all years.

## 5. Evidence for every part (simulated boxes, data v2)

| part | test | effect (seen / unseen) | placebo |
|---|---|---|---|
| personal forecast (vs v4's city forecast) | idea 20 | −3.74 / −2.00 % | another node's forecast: −6.8 / −5.8 % worse than the real one |
| box correction on top of the personal forecast | idea 20 | −0.67 / −0.70 % | |
| node memory | ABLATION, E17 | −1.0 / −1.05 % | another node's table: no gain |
| residual output | ABLATION | −0.42 / −0.93 % | |
| all training windows | ABLATION, E10 | −0.72 / −0.47 % (1 M vs 200 k) | |
| GNN in the cloud | ABLATION, E11b | −0.58 / −0.76 % (v4's broadcast) | GNN forecast one week earlier: worse than none |
| 3-model ensemble | idea 24 (V4-FINAL) | +0.6 skill (network model), +1.0 (fallback) | |
| fault training | E13, V4-FINAL | robust to dead / spike / stuck / drift; ≈ free with all windows | |
| two-model switch, self-check | E12, E19 | never worse than the box alone; −0.32 % seen | |
| v4 vs box alone (2.59 M windows) | V4-FINAL | −3.27 / −4.27 % (skill 19.97 / 21.99) | |
| **v5 vs box alone** | **V5-FINAL** (2.59 M windows) | **−6.59 / −6.09 %; skill 23.10 / 23.90 (ensemble 23.32 / 24.12); v5 vs v4 −3.43 / −1.91 %** | |

## 6. Tested and NOT in v5 (negative results, report them)

| idea | result | experiment |
|---|---|---|
| wind direction (measured or ERA5) | = its 180° placebo | E1, v1 |
| transport physics (advection-diffusion-reaction block) | noise level | v1 H2 |
| mixing height in the cloud | real but tiny (−0.08 / −0.16 %) | E18 |
| box physics engine (NH4NO3 thermodynamics, stability) | ≈ placebo | E20 |
| consensus filter | ≈ placebo once memory is there | ABLATION |
| richer memory (weekday, wind sector) | ≈ placebo | idea 22 |
| learned broadcast message | same budget: slightly worse; +6 bytes: −0.26 / −0.35 % (just short) | idea 21 |
| on-device online adaptation | −0.27 %, mostly generic (≈ placebo) | idea 23 |
| longer GNN training | worse | idea 25 |
| 48 h window, helper task | no gain | idea 26 |
| one model for every broadcast age | weak fresh, hurt by a missing broadcast | E9, E12 |
| GA / PSO node placement | no method beats a random 10 | E16 |
| learned send rule, reconciliation, copying cloud states into the box | no gain / hurts | E7, E15b, v1 H4 |

Explicit atmospheric physics adds nothing at 1-3 h here: Delhi's winter air moves 4-11 km per hour inside one
well-mixed basin, and the graph model already sees the shared change and the daily cycles. It may matter at longer
horizons and with upwind nodes outside the city (`docs/NOVELTY_IDEAS.md` ideas 15 and 19).

## 7. Legitimacy checks

- True PM is a target only; every gap fill looks backwards; cloud forecasts are out-of-fold (overlap asserted 0); new
  boxes join the graph with their sensors only.
- Data v2 fixed a small simulator leak; the headline was re-measured and unchanged.
- Placebos for every network input lose the gain; reference arms reproduce exactly across runs; the cloud training is
  deterministic (bit-identical across runs).
- Node memory survives removing the simulated humidity error (E17).
- Caveats: simulated sensors; one city; the test period was used for many decisions; only 5 unseen stations; the
  self-check came from seeing one failing station; v5's per-box message is unicast (the cloud must reach each box).
  A real box next to a CPCB station is the final proof.

## 8. Where everything is

`experiments/exp_v5cloud.py` + `experiments/exp_v5final.py` (V5-FINAL), `docs/EXPERIMENTS.md` (every experiment),
`docs/HANDOFF.md` (status, how to run), `docs/NOVELTY_IDEAS.md` (ideas 1-26), `docs/ARCH_V4.md` (previous design),
`simulator.py` + notebooks 01-04, `firmware/aqi_node/` (the v5 inputs, memory, ensemble and switches are not in the
firmware yet).
