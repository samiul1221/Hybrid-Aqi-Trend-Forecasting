# Handoff: where the research stands (updated 25 Nov 2026)

Read this first in a new session, then `CLAUDE.md` (rules) and `docs/EXPERIMENTS.md` (every experiment, full numbers).
Branch: `arch-v2-experiments` (nothing of 22-23 Nov is committed yet, see section 8).

---

## 1. The project in one paragraph

B.Tech research prototype. Low-cost ESP32 sensor boxes forecast PM2.5 / PM10 1-3 h ahead on the device. A cloud
model that sees ALL boxes sends each box a few bytes of "network information"; the small box model (GDC-CNN, Keras →
TFLite) uses it. All results so far are on **simulated boxes** (`simulator.py`) driven by real CPCB station data
(32 Delhi-NCR stations, 2018 - Sep 2026; train 2018-23, val 2024, test 2025-26; 5 hold-out stations never trained on
= "unseen"). Target = change of ln(1+PM) from hour t to t+h. Skill = 100 (1 - RMSE / RMSE of "no change").
Training only on Kaggle, never on the laptop.

## 2. The current architecture: v5 (25 Nov) — full write-up in `docs/ARCH_V5.md`

```
Cloud: GNN T1 (graph of all boxes, distance prior, weather of hour t only)
       → each box gets ITS OWN +1..+3 h forecast P_i (6 B) + regional level R (2 B), every hour (unicast)
Box:   24 h window + ctx + node memory + P_i + gaps R − own → 3 × GDC-CNN (ensemble) → forecast = P_i + correction
       fault-trained; fallback to the box-alone model (also an ensemble of 3) when the forecast is not current (E12)
       or the box fails its self-check (E19 rule B); NO consensus, NO LightGBM in v5
```
Naming: **architecture v5** = this design. `V5-FINAL` = its measurement (`exp_v5cloud.py` then `exp_v5final.py`).
v4 (`docs/ARCH_V4.md`: city-wide broadcast from LightGBM after the GNN) is kept as the comparison arm.
"data v2" = the leak-fixed simulated data (unrelated to architecture versions).

## 3. Results so far (details and CIs in `docs/EXPERIMENTS.md`)

| exp | question | answer |
|---|---|---|
| E11 | full model on 1 M windows | mem 19.60 / 21.56 vs ctx 16.77 / 18.02; −2.91 % seen (missed the pre-set −3 % by 0.09), −3.85 % unseen |
| E11a/b | LightGBM beside or after the GNN? | **after wins**: stack vs lgb −0.87 % seen, −0.95 % unseen (CI < 0); placebo (week-old GNN) worse than nothing; future weather no help |
| E12 | stale broadcast | split model worse than box-alone already at 1 h old → two-model switch (switch0) = no-regret |
| E13 | faulty PM sensor | memory model hurt MORE by spikes/drift; dead sensor wrecks all clean-trained models; fault-augmented training fixes most (−0.5 clean skill) |
| E14 | how many nodes | 10 nodes keep 69 % / 77 % of the 27-node gain |
| E15a | cloud severe events | onset recall 36-49 % (PM2.5 "Poor"), persistence 0 %; hindcast |
| E16 | GA / PSO node placement | **fails**: no search method beats a random 10 on test (search overfits 2024) |
| E2 rerun | sensor value on clean data | holds: MQ-7 gain 0.53 → 0.48, still 2nd after fans |
| FINAL | proposed model, data v2 | all 3 checks pass: mem-stack-aug vs ctx −3.08 % seen / −4.30 % unseen; leak check 19.55 / 21.51 ≈ E11 |
| ABLATION | does every part contribute? | 5 of 6 yes (memory, regional forecast, GNN, residual, 1 M data; all survive Bonferroni); **consensus filter no** (≈ its placebo) → dropped |
| E15b | box in practice | onset recall 0.46 vs 0.41 box alone; 80 % band covers 78 %; better at 25/27 + 5/5 stations; Faridabad +49 % worse |
| E19 | per-node safeguard | no-truth rule B (own sensor vs region corr in 2024) flags only Faridabad: −0.32 % seen, unseen unchanged (partly post-hoc) |
| V4-FINAL | v4 on all 2.59 M windows | passes: −3.27 / −4.27 % vs box alone; skill 19.97 / 21.99 |
| idea 20 | personal forecast per box | **breakthrough**: −3.74 / −2.00 % vs v4; −7.3 / −6.6 % vs box alone; box adds −0.7 % on top |
| idea 24 | 3-model ensemble | +0.6 skill (network model), +1.0 (fallback) |
| ideas 21-23, 25, 26, E18, E20 | learned message, richer memory, adaptation, longer GNN training, 48 h window, mixing height, box physics | all fail (see `docs/EXPERIMENTS.md`) |

Kill rules are written in each script header BEFORE the run and never changed; two rules turned out too weak (E12
age 1 h, E13 mean dominated by dead faults) — reported, not changed.

## 4. Legitimacy audit (23 Nov) — read before claiming anything

- No PM leakage found: true PM is target only; past-only fills; out-of-fold cloud forecasts (overlap asserted 0);
  placebos lose the gains; reference arms reproduce exactly across runs (ctx 16.01 / 17.48, lgb 17.73 / 19.92).
- **Leak fixed (data v2):** the simulator interpolated short gas gaps (future value, 1.3-2.4 % of hours) and used a
  month-hour gas climatology over all years. Now: last value carried forward (≤ 3 h), climatology from 2018-23 only
  (`simulator.py` `fill_gas`, `TRAIN_LAST_YEAR`; notebook 02 cell "typical gas level"). Only the 4 gas features changed
  (corr old/new 0.96-0.995). Old data v1 deleted 25 Nov to free disk (regenerable from git history: simulator.py before the fix). Everything up to E15a used
  v1 (comparisons stand: all arms got the same inputs); E2 rerun, E16, gnnreg v2, FINAL, ABLATION use v2.
- **Biggest open risk:** about half (46 %) of the node-memory signal (per clock-hour offset) comes from the
  SIMULATOR's sensor error (humidity / inside warming), 54 % from real CPCB patterns (which persist, corr 0.85). So the
  memory gain is partly a simulator assumption. Proposed but NOT run: **E17** = re-simulate with the humidity bias
  halved / off and re-test memory. Real-box co-location is the final proof.
- Other caveats: same test period reused for many decisions (user said freshness of data is not a concern); only 5
  unseen stations (FINAL saves per-station results); the cloud graph model's own scores are hindcasts.

## 5. Status (26 Nov)

- **V5-FINAL done, all 3 pre-registered checks pass** (`data/6_experiments/v5final/`, write-up in `docs/EXPERIMENTS.md`):
  v5 vs box alone −6.59 % seen / −6.09 % unseen RMSE; skill 23.10 / 23.90 (3-model ensemble 23.32 / 24.12);
  v5 beats v4 by −3.43 / −1.91 %; R² 0.944 / 0.951 at +1 h; onset recall 0.53 at +3 h; 25/27 + 5/5 stations better.
- Deployable files: `v5final/v5.tflite`, `v5_model.h`, `ctx-aug.tflite` (fallback), `v5cloud/cloud_gnn_T1_final.pt` (cloud).
- Next (not started): baseline table on the same data (plan and data-compatibility check of every paper: `docs/BASELINES.md`; persistence, LightGBM, LSTM/GRU, small Transformer, GNN
  alone); manuscript update to v5; ESP32 on-device timing / RAM; firmware for v5 (memory, ensemble, switches);
  real-box co-location; deployment retrain on all years.
- Live progress of a running kernel: `uv run python experiments/kaggle_exp.py logs <name> --as <account>`.
- Memory lesson: training on 2.59 M windows needs the `Batches` feeder + `keras.backend.clear_session()`.

## 6. Kaggle setup (4 accounts, user's decision)

- **Live progress of a RUNNING kernel:** `uv run python experiments/kaggle_exp.py logs <name> --as <account>`
  (streams the log for 60 s, prints the finished-arm result lines). Needs kaggle CLI ≥ 2.2.5, installed as a uv tool:
  `uv tool install kaggle --with six --force` (2.2.5 forgot its `six` dependency; plain `uv tool upgrade` breaks it).
- `experiments/kaggle_exp.py push|status|get|logs <name> [--smoke] [--as <account>]`; `features --as <account>` uploads
  `data/4_features` as `<account>/aqi-features` (new version if it exists). Each `exp_<name>.py` builds the notebook
  from notebook 04's cells.
- Accounts → `.env` keys: samiulseikh = `KAGGLE_API2` (main), samseikhnsut = `KAGGLE_API`, samseikh = `KAGGLE_API3`,
  seikhsam = `KaGGLE_API4` (sic). The user decided to use all four to run things in parallel and takes
  responsibility for Kaggle's terms (an earlier session had flagged the ToS risk; the user accepted it).
- Data version per account: samiulseikh v2, seikhsam v2, samseikhnsut v1, samseikh v1.
- A kernel that reads another kernel's output (`KERNELS = [...]`, e.g. final2 / ablation read gnnreg) must run on the
  SAME account as that kernel (private).
- Max 2 GPU sessions per account. Two stale queued smoke kernels on samiulseikh (`aqi-exp-gnnreg`, `aqi-exp-final`)
  block its GPU slots; they are not needed.
- Always smoke-test first (`--smoke`), and before trusting a results.csv check seeds (0, 1, 2) and sizes: smoke outputs
  go to `data/6_experiments/<name>_smoke/`.
- `get` OVERWRITES `data/6_experiments/<name>/`: move old results aside first (e.g. `probe_v1`, `gnnreg` = v1 GNN,
  `gnnreg_v2` = v2 GNN).
- The kaggle CLI's dataset upload breaks on the full project path (spaces): `features` runs it from inside
  `kaggle/_staging/`.

## 7. Files added 22-23 Nov

`experiments/`: `exp_gnnreg.py` (E11a GNN regional forecast; now fair T1 only), `exp_gnnfirst.py` (E11b),
`exp_final.py` (E11), `exp_twomodels.py` (E12), `exp_faults.py` (E13), `exp_nodes.py` (E14), `e15_events.py` (E15a,
laptop), `exp_placement.py` (E16), `exp_final2.py` (FINAL), `exp_ablation.py` (ABLATION), `e15b_box.py` (E15b, laptop);
`kaggle_exp.py` (`--as`, `features`). Changed: `simulator.py`, `notebooks/02_simulator.ipynb` (leak fix),
`docs/EXPERIMENTS.md`. Untracked leftovers: `kaggle/tempCodeRunnerFile.py`, `old_Distributed Air Quality Forecasting
Architecture.png`.

## 8. Still to do (in order)

**Architecture to-do (24 Nov, user's list; details in `docs/NOVELTY_IDEAS.md` ideas 20-26), test BEFORE the final
big-data run:** 1. personal cloud forecast per box, 2. learned 8-byte message, 3. richer node memory (weekday, wind
sector, season), 4. on-device online adaptation, 5. tiny on-device ensemble, 6. stronger cloud GNN (longer window,
learned graph, longer training), 7. longer box window + side task. Plan: 1, 3, 5, 7 first in parallel (CPU, 200 k
windows); 1 needs the GNN to save per-station forecasts (one ~25 min GPU run); 2, 4, 6 after.


1. When FINAL + ABLATION finish: download, check (seeds, no errors, repro values), run E15b, write up.
2. Update the architecture doc (section 2) and `docs/EXPERIMENTS.md` section 5 / 6 (learnings, ranked novelty: E16 and
   E11b change the list).
3. Optional, recommended: **E17** simulator-bias sensitivity for node memory (section 4).
4. Commit the 22-23 Nov work on `arch-v2-experiments` (only when the user asks; do not commit `.env`).

## 9. How the user wants to work

- Plain, simple language; short progress lines while working; at the end say what / why / how in a few lines.
- Code style: student-readable plain functions, short WHY comments, no frameworks (see `CLAUDE.md`).
- Do not poll Kaggle in a loop; check when the user says "check". Give time estimates instead.
- Honest results: pre-registered rules, report failures, say what is a simulator assumption.
