# Idea 20, step 1 (GPU, data v2): the cloud graph model's PERSONAL forecast for every box, not only the city average.
# Same training as exp_gnnreg / exp_v4cloud (T1, fair, 3 out-of-fold fold models + 1 final model), but it also keeps,
# for every (unit, hour, station), the graph model's own +1..+3 h forecast for THAT station:
#   training stations, training years  -> the fold model that did not see that block of hours (out-of-fold)
#   training stations, val / test      -> the final model (graph of the 27 training stations, as in training)
#   the 5 hold-out stations, val / test -> the final model run on the graph of ALL 32 stations: a new box joins the
#                                          network; its SENSOR data is an input, its true PM never is
# Output: gnn_regional.npz (G0..G2, as before) and gnn_personal.npz (P0..P2: [hour, 32 stations, 6], NaN = none).
# The box experiment that uses it: exp_personal.py.
from nb import nb04_cells, code, md, patch, notebook
import exp_gnnreg as gr

GPU = True
DATASETS = ["samiulseikh/aqi-features"]

STATION_FORECAST = """
# the graph model's own +1..+3 h forecast for every station of a graph `idx`, for a list of (unit, hour) samples
@torch.no_grad()
def station_forecast(model, pairs, idx, batch_size=128):
    model.eval()
    if len(pairs) == 0:
        return np.zeros((0, len(idx), 6), np.float32)
    idx_t = torch.tensor(idx, device=DEVICE)
    dist_p, bearing_p = geometry(lat[idx], lon[idx])
    out_all = []
    for k in range(0, len(pairs), batch_size):
        b = make_batch(pairs[k:k + batch_size], idx_t)
        with torch.autocast(DEVICE, dtype=torch.float16, enabled=USE_AMP):
            out = model(b, dist_p, bearing_p)
        out_all.append(out["y"][:, :, [0, 1, 2, 6, 7, 8]].float().cpu().numpy())   # [batch, station, 6]
    return np.concatenate(out_all)

ALL_IDX = np.arange(len(g0["stations"]))
HOLD_IDX = np.flatnonzero(g0["holdout"])
"""


def swap(text, old, new):
    assert text.count(old) == 1, old[:60]
    return text.replace(old, new)


def main_cell():
    c = gr.GNN_CELLS[2]
    c = swap(c, '    G = {u: np.full((len(grids[u]["ts"]), 6), np.nan, np.float32) for u in range(3)}\n',
             '    G = {u: np.full((len(grids[u]["ts"]), 6), np.nan, np.float32) for u in range(3)}\n'
             '    P = {u: np.full((len(grids[u]["ts"]), len(ALL_IDX), 6), np.nan, np.float32) for u in range(3)}   # personal\n')
    c = swap(c, '''        for u in range(3):
            k = unit_all[held] == u
            G[u][hour_all[held][k]] = pred[k]
''', '''        per = station_forecast(fold_model, all_pairs[torch.tensor(held, device=DEVICE)], train_idx)
        for u in range(3):
            k = unit_all[held] == u
            G[u][hour_all[held][k]] = pred[k]
            P[u][np.ix_(hour_all[held][k], train_idx)] = per[k]
''')
    c = swap(c, '''    for u in range(3):
        k = unit_all[rest] == u
        G[u][hour_all[rest][k]] = pred[k]
''', '''    per = station_forecast(final_model, all_pairs[torch.tensor(rest, device=DEVICE)], train_idx)
    new = station_forecast(final_model, all_pairs[torch.tensor(rest, device=DEVICE)], ALL_IDX)[:, HOLD_IDX]
    for u in range(3):
        k = unit_all[rest] == u
        G[u][hour_all[rest][k]] = pred[k]
        P[u][np.ix_(hour_all[rest][k], train_idx)] = per[k]
        P[u][np.ix_(hour_all[rest][k], HOLD_IDX)] = new[k]
    print("personal forecasts filled (unit 0): training stations", round(float(np.isfinite(P[0][:, train_idx, 0]).mean()), 3),
          "| hold-out stations", round(float(np.isfinite(P[0][:, HOLD_IDX, 0]).mean()), 3), flush=True)
''')
    c = swap(c, "    return G\n", "    return G, P\n")
    c = swap(c, '''    G = gnn_regional(run)
    saved.update({f"{SAVE_KEY[run]}{u}": G[u] for u in range(3)})''', '''    G, P = gnn_regional(run)
    saved.update({f"{SAVE_KEY[run]}{u}": G[u] for u in range(3)})
    np.savez_compressed(OUT / "gnn_personal.npz", ts=g0["ts"], split=SPLIT_ALL, **{f"P{u}": P[u] for u in range(3)})''')
    return c


def build(smoke):
    cells = nb04_cells()[:44]
    if smoke:
        cells[4] = patch(cells[4], "SMOKE = not ON_KAGGLE", "SMOKE = True")
    cells[0] = md("# Idea 20: the cloud graph model's personal forecast for every box (out-of-fold), notebook 04 Part A")
    cells[6] = code(gr.RUNS_CELL)
    return notebook(cells + [md("## Regional and personal forecasts")] +
                    [code(gr.GNN_CELLS[0]), code(gr.GNN_CELLS[1]), code(STATION_FORECAST), code(main_cell())])
