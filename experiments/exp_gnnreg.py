# Experiment 11a (GPU): the cloud graph model (T1) as the SOURCE of the regional broadcast.
# Question (from the user): why is the LightGBM regional forecaster beside the graph model, and not after it?
# This notebook only makes the missing ingredient: for EVERY hour of every unit, the mean over the 27 training stations of
# the graph model's +1..+3 h forecasts (PM2.5, PM10) = "GNN regional forecast". It is out-of-fold, like the LightGBM one:
#   train years  -> forecast of a graph model trained WITHOUT that block of hours (+- 30 h), 3 folds as in notebook 04 cell 52
#   val / test   -> forecast of the graph model trained on all training hours
# The second notebook (exp_gnnfirst.py) reads gnn_regional.npz and trains the box models.
# Sanity checks written to gnnreg_check.csv: skill of the final graph model on test (T1 seed 0 in experiment 1 scored
# 26.12 for +1..+6 h at the seen stations WITH future weather), and the fold / training-hour overlap check (must be 0).
# FAIRNESS FIX (22 Nov, before the full run): T1 in experiment 1 reads ERA5 ACTUAL weather of t+1..t+6 (an oracle; old
# forecasts are not archived). The LightGBM source only sees weather of hour t. So the main source "T1" here has future
# weather OFF (fair, deployable); "T1-oracle" (future weather ON) is kept only as an upper-bound reference arm.
from nb import nb04_cells, code, md, patch, notebook

GPU = True
DATASETS = ["samiulseikh/aqi-features"]

RUNS_CELL = """
# graph model T1 (graph, distance prior, no wind), seed 0. Switches = (graph, wind, ADR, future weather)
RUNS = {"T1": dict(switches=(True, False, False, False), seed=0),          # fair: weather of hour t only, like LightGBM
        "T1-oracle": dict(switches=(True, False, False, True), seed=0)}  # upper bound: ERA5 actual future weather
VARIANTS = ["T1"]          # 23 Nov: oracle dropped (E11b: future weather does not help the box), halves the GPU time
                           # (exp_gnnfirst reads O0..O2: re-add "T1-oracle" here to re-run it)
SAVE_KEY = {"T1": "G", "T1-oracle": "O"}                                 # keys in gnn_regional.npz: G0..G2, O0..O2
"""

GNN_CELLS = [
    """
# every (unit, hour) with a full 24 h window and 6 future hours: the hours the regional forecast is needed for
SPLIT_ALL = g0["split"]
all_hours = []
for u, g in grids.items():
    T = len(g["ts"])
    t = np.arange(23, T - H)
    if SMOKE:
        t = t[::250]
    all_hours += [(u, int(x)) for x in t]
all_pairs = torch.tensor(all_hours, device=DEVICE)
print(len(all_pairs), "samples; splits:", pd.Series(SPLIT_ALL).value_counts().to_dict())
""",
    """
# mean over the training stations of the graph model's +1..+3 h forecasts, for a list of (unit, hour) samples
@torch.no_grad()
def regional_forecast(model, pairs, batch_size=128):
    model.eval()
    out_all = []
    if len(pairs) == 0:
        return np.zeros((0, 6), np.float32)
    for k in range(0, len(pairs), batch_size):
        b = make_batch(pairs[k:k + batch_size], TRAIN_IDX)
        with torch.autocast(DEVICE, dtype=torch.float16, enabled=USE_AMP):
            out = model(b, dist, bearing)
        y = out["y"][:, :, [0, 1, 2, 6, 7, 8]].float()          # [batch, station, 6]: PM2.5 +1..+3, PM10 +1..+3
        out_all.append(y.mean(1).cpu().numpy())
    return np.concatenate(out_all)
""",
    """
# one variant: train the final model + one extra model per fold (each without one block of training hours +- 30 h),
# forecast every hour (out-of-fold on training hours), then the sanity checks of that variant
hours = train_pairs[:, 1].cpu().numpy()
FOLDS_N = 3
blocks = np.array_split(np.unique(hours), FOLDS_N)
cuts = [-np.inf] + [b.min() for b in blocks[1:]] + [np.inf]            # same folds as notebook 04, cell 52
hour_all = all_pairs[:, 1].cpu().numpy()
unit_all = all_pairs[:, 0].cpu().numpy()
is_train_hour = SPLIT_ALL[hour_all] == "train"
fold_of = np.searchsorted(np.array(cuts[1:-1]), hour_all, side="right")   # which block every hour is in
LOGPM = np.log1p(g0["pm"][:, train_idx])                                # true PM: only the sanity-check target
start = time.time()
check, saved = [], {}

def gnn_regional(run):
    final_model, _, final_val = train_teacher(run, train_pairs)
    G = {u: np.full((len(grids[u]["ts"]), 6), np.nan, np.float32) for u in range(3)}
    for fold in range(FOLDS_N):
        lo, hi = max(cuts[fold], hours.min()), min(cuts[fold + 1] - 1, hours.max())
        outside = ~((hours >= lo - 30) & (hours <= hi + 30))
        fold_model, _, fold_val = train_teacher(run, train_pairs[torch.tensor(outside, device=DEVICE)])
        held = is_train_hour & (fold_of == fold)
        overlap = int(((hours[outside] >= lo) & (hours[outside] <= hi)).sum())     # training hours inside the held-out block
        assert overlap == 0, "leak: the fold model saw the hours it forecasts"
        pred = regional_forecast(fold_model, all_pairs[torch.tensor(held, device=DEVICE)])
        for u in range(3):
            k = unit_all[held] == u
            G[u][hour_all[held][k]] = pred[k]
        check.append(dict(run=run, what=f"fold {fold}", held_hours=int(held.sum()), train_windows=int(outside.sum()), overlap=overlap, val_rmse=fold_val))
        del fold_model
        torch.cuda.empty_cache()
        print(check[-1], f"{(time.time() - start) / 60:.0f} min", flush=True)
    rest = ~is_train_hour                                               # validation, test (and any gap) hours: the final model
    pred = regional_forecast(final_model, all_pairs[torch.tensor(rest, device=DEVICE)])
    for u in range(3):
        k = unit_all[rest] == u
        G[u][hour_all[rest][k]] = pred[k]
    print(run, "filled share per unit:", [round(float(np.isfinite(G[u][:, 0]).mean()), 3) for u in range(3)])
    # sanity 1: the final graph model's own skill on every 5th test sample at the training stations
    # (E1: T1-s0 = 26.12 for 1-6 h with future weather; E1 T0 lost 1.3 % RMSE without it, so expect ~25 for "T1")
    test_check = sample_pairs("test", train_idx)[::5]
    if SMOKE:
        test_check = test_check[:64]
    p = predict(final_model, test_check, train_idx)
    m = p["y_mask"]
    skill_16 = 100 * (1 - np.sqrt((((p["y_hat"] - p["y"]) ** 2) * m).sum() / ((p["y"] ** 2) * m).sum()))
    check.append(dict(run=run, what="final model, test seen, +1..+6 h skill", value=round(float(skill_16), 2), reference_E1_T1_s0=26.12, val_rmse=final_val))
    # sanity 2: the regional forecast (mean of per-station forecasts) against the true mean change, test hours
    for j, (pol, h) in enumerate([(0, 1), (0, 2), (0, 3), (1, 1), (1, 2), (1, 3)]):
        tgt = np.full(len(LOGPM), np.nan)
        tgt[:-h] = np.nanmean(LOGPM[h:, :, pol] - LOGPM[:-h, :, pol], 1)
        ok = (SPLIT_ALL == "test") & np.isfinite(tgt) & np.isfinite(G[0][:, j])
        check.append(dict(run=run, what=f"GNN regional forecast, output {j}, test skill vs zero change", value=round(float(100 * (1 - np.sqrt(np.mean((G[0][ok, j] - tgt[ok]) ** 2) / np.mean(tgt[ok] ** 2)))), 2), n=int(ok.sum())))
    del final_model
    torch.cuda.empty_cache()
    return G

for run in VARIANTS:
    G = gnn_regional(run)
    saved.update({f"{SAVE_KEY[run]}{u}": G[u] for u in range(3)})
    np.savez_compressed(OUT / "gnn_regional.npz", ts=g0["ts"], split=SPLIT_ALL, **saved)   # saved after each run (timeouts)
    pd.DataFrame(check).to_csv(OUT / "gnnreg_check.csv", index=False)
print(pd.DataFrame(check).to_string())
print("total minutes:", round((time.time() - NOTEBOOK_START) / 60))
""",
]


def build(smoke):
    cells = nb04_cells()[:44]
    if smoke:
        cells[4] = patch(cells[4], "SMOKE = not ON_KAGGLE", "SMOKE = True")
    cells[0] = md("# Experiment 11a: graph-model regional forecast for every hour (out-of-fold), built from notebook 04 Part A")
    cells[6] = code(RUNS_CELL)
    return notebook(cells + [md("## GNN regional forecast")] + [code(c) for c in GNN_CELLS])
