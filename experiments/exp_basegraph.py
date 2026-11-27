# Baselines, phase 2 (GPU, data v2): NETWORK (graph) forecasters from the literature, on the SAME data as V5-FINAL.
# Every model sees exactly what our cloud graph model T1 sees: all boxes' 24 h windows of the 23 simulated sensor features
# + ERA5 weather up to hour t (no future weather), station position / static info; same target (change of ln PM,
# +1..+6 h trained, +1..+3 h scored), same training loop as notebook 04 (Huber + pinball, AdamW, early stopping on
# 2024), trained on the 27 training stations 2018-2023. At val / test every model forecasts every box: training
# stations on the 27-node graph, the 5 hold-out stations by joining the 32-node graph (sensors in, true PM never), the
# same way v5's personal forecast is made. Scored against v5 on the V5-FINAL test windows (P[unit][row, station]).
# Models (compact re-implementations of each paper's core idea; shared input embedding and output head):
#   pm25gnn   PM2.5-GNN (Wang et al., SIGSPATIAL 2020): GRU over the hours, at every hour a wind-advection edge MLP
#   wddstg    WDDSTG-Net (Sci. Total Environ. 2024): LSTM over time + wind-direction dynamic directed GAT
#   dggnn     DGGNN (Env. Modelling & Software 2025): GRU + two GCN branches, static distance graph + dynamic wind graph
#   stbernt   ST-BernT (IEEE 2025): Transformer over time + Bernstein-polynomial spectral graph convolution on the
#             geographic + correlation adjacency (correlation of the boxes' sensor PM2.5 in the training years)
#   wsdst     WSDST-GAT (IJGI 2026): Transformer encoder + wind speed / direction dynamic GAT + Transformer decoder
#             (= notebook 04's T2 switches without future weather)
#   transnet  TransNet-style (npj Clean Air 2026): + advection-diffusion-reaction block (= T3 without future weather);
#             the official TransNet code is phase 3
# Our GNN alone (T1) needs no training here: its forecasts are V5-FINAL's personal forecasts (rhat_pers).
# Output: graph_preds_<run>.npz (rows of val/test hours, P0..P2 [row, 32, 6] float16), basegraph_check.csv
import os
from nb import nb04_cells, code, md, patch, notebook
import exp_pcloud as pc

GPU = True
DATASETS = ["samiulseikh/aqi-features"]
GROUP = os.environ.get("BASEGRAPH_GROUP", "all")          # exp_basegraph1 / 2 split the models over two accounts
GROUPS = {"1": ["pm25gnn", "wddstg", "dggnn"], "2": ["stbernt", "wsdst", "transnet"],
          "all": ["pm25gnn", "wddstg", "dggnn", "stbernt", "wsdst", "transnet"]}

RUNS_CELL = """
# the graph baselines (seed 0 each, like T1); 'switches' only matter for the two notebook-04 models (wsdst, transnet)
RUNS = {name: dict(switches=(True, name in ("wsdst", "transnet"), name == "transnet", False), seed=0)
        for name in ["pm25gnn", "wddstg", "dggnn", "stbernt", "wsdst", "transnet"]}
VARIANTS = __VARIANTS__
"""

MODELS = """
# the graph baselines. Shared: notebook 04's Embedding (values + masks + static) and an output head with the band
class Head(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.out = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 3 * 2 * H))

    def forward(self, h):                                          # h: [B, N, D] -> y, q10, q90 [B, N, 12]
        y, lo, hi = self.out(h).chunk(3, dim=-1)
        return dict(y=y, q10=y - F.softplus(lo), q90=y + F.softplus(hi))


def valid_of(b):                                                   # station has any sensor data in its window
    return (b["M"][..., :23].sum(dim=(2, 3)) > 0).float()


def receive(weights, valid):                                       # w[i -> j] -> row-normalised [receiver, sender] + self loop
    n = weights.shape[-1]
    a = weights.transpose(1, 2) * valid[:, None, :] + torch.eye(n, device=weights.device)[None]
    return a / a.sum(-1, keepdim=True)


def wind_of(b, dist, bearing):
    return wind_prior(b["wind_t"][..., 0], b["wind_t"][..., 1], dist, bearing)


class RNNGraph(nn.Module):                                         # wddstg (LSTM + wind GAT) and dggnn (GRU + 2 GCNs)
    def __init__(self, kind):
        super().__init__()
        d = SETTINGS["d_model"]
        self.kind = kind
        self.embed = Embedding(d)
        self.rnn = (nn.LSTM if kind == "wddstg" else nn.GRU)(d, d, batch_first=True)
        if kind == "wddstg":
            self.gats = nn.ModuleList([WindGAT(d) for _ in range(2)])
        else:
            self.dist_lin = nn.ModuleList([nn.Linear(d, d) for _ in range(2)])
            self.wind_lin = nn.ModuleList([nn.Linear(d, d) for _ in range(2)])
            self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(2)])
        self.head = Head(d)

    def forward(self, b, dist, bearing):
        B, N, L, _ = b["X"].shape
        valid = valid_of(b)
        z, _ = self.rnn(self.embed(b["X"], b["M"], b["S"]).reshape(B * N, L, -1))
        h = z[:, -1].reshape(B, N, -1)
        wind = wind_of(b, dist, bearing)
        if self.kind == "wddstg":                                 # directed graph: edges point downwind
            for gat in self.gats:
                h, _ = gat(h, wind, valid)
        else:                                                      # static geography + dynamic wind, summed
            a_dist = receive(distance_prior(dist)[None].expand(B, -1, -1), valid)
            a_wind = receive(wind, valid)
            for lin_d, lin_w, norm in zip(self.dist_lin, self.wind_lin, self.norms):
                h = norm(h + F.gelu(lin_d(a_dist @ h) + lin_w(a_wind @ h)))
        return self.head(h)


class PM25GNN(nn.Module):                                          # graph message passing inside the recurrence, every hour
    def __init__(self):
        super().__init__()
        d = SETTINGS["d_model"]
        self.embed = Embedding(d)
        self.edge = nn.Sequential(nn.Linear(d + 2, d), nn.GELU(), nn.Linear(d, d))
        self.cell = nn.GRUCell(2 * d, d)
        self.head = Head(d)

    def forward(self, b, dist, bearing):
        B, N, L, _ = b["X"].shape
        valid = valid_of(b)
        e = self.embed(b["X"], b["M"], b["S"])                    # [B, N, L, D]
        wind = receive(wind_of(b, dist, bearing), valid)           # advection weight j -> i  (current-hour wind)
        near = receive(distance_prior(dist)[None].expand(B, -1, -1), valid)
        # ponytail: one wind field for all 24 h (make_batch only gives the wind of hour t); per-hour wind if it matters
        edge_attr = torch.stack([wind, near], dim=-1)              # [B, N, N, 2]
        h = torch.zeros(B * N, e.shape[-1], device=e.device, dtype=e.dtype)
        for l in range(L):
            hs = h.reshape(B, N, -1)
            msg = self.edge(torch.cat([hs[:, None].expand(B, N, N, -1), edge_attr.to(hs.dtype)], dim=-1))   # sender j
            m = (msg * (wind + near)[..., None].to(hs.dtype) / 2).sum(2)                                     # into i
            h = self.cell(torch.cat([e[:, :, l], m], dim=-1).reshape(B * N, -1), h)
        return self.head(h.reshape(B, N, -1))


class STBernT(nn.Module):                                          # Transformer over time + Bernstein spectral graph conv
    def __init__(self, K=4):
        super().__init__()
        d = SETTINGS["d_model"]
        self.K = K
        self.embed = Embedding(d)
        self.register_buffer("pos", position_codes(24, d), persistent=False)
        self.time_layers = nn.ModuleList([TimeLayer(d, SETTINGS["heads"], SETTINGS["dropout"]) for _ in range(SETTINGS["layers"])])
        self.theta = nn.Parameter(torch.ones(2, K + 1))
        self.lins = nn.ModuleList([nn.Linear(d, d) for _ in range(2)])
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(2)])
        self.head = Head(d)

    def forward(self, b, dist, bearing):
        B, N, L, _ = b["X"].shape
        valid = valid_of(b)
        z = (self.embed(b["X"], b["M"], b["S"]) + self.pos).reshape(B * N, L, -1)
        for layer in self.time_layers:
            z, _ = layer(z)
        h = z[:, -1].reshape(B, N, -1).float()
        # ponytail: the graph is told apart by its size (27 = training stations, 32 = all), the only two used here
        idx = train_idx if N == len(train_idx) else all_idx
        corr = CORR_T[idx][:, idx]
        geo = distance_prior(dist)
        a = (geo / geo.max() + corr)[None] * valid[:, None, :] * valid[:, :, None]           # geographic + correlation
        deg = a.sum(-1).clamp_min(1e-6) ** -0.5
        lap = torch.eye(N, device=h.device)[None] - deg[:, :, None] * a * deg[:, None, :]    # normalised Laplacian, eig in [0, 2]
        two = 2 * torch.eye(N, device=h.device)[None] - lap
        for layer, (lin, norm) in enumerate(zip(self.lins, self.norms)):
            out = 0
            for k in range(self.K + 1):                                                       # sum_k theta_k C(K,k)/2^K (2I-L)^(K-k) L^k h
                t = h
                for _ in range(k):
                    t = lap @ t
                for _ in range(self.K - k):
                    t = two @ t
                out = out + F.relu(self.theta[layer, k]) * math.comb(self.K, k) / 2 ** self.K * t
            h = norm(h + F.gelu(lin(out)))
        return self.head(h)


def make_model(run):
    if run in ("wsdst", "transnet"):
        return Teacher(*RUNS[run]["switches"])                     # notebook 04's own blocks, future weather off
    return {"pm25gnn": PM25GNN, "stbernt": STBernT}.get(run, lambda: RNNGraph(run))()
"""

CORR_CELL = """
# ST-BernT's correlation graph: Pearson correlation of the boxes' own sensor ln PM2.5 over the TRAINING hours (no truth)
train_hours = g0["split"] == "train"
corr = pd.DataFrame(g0["X"][train_hours][:, :, 0]).corr(min_periods=500).to_numpy()
corr = np.nan_to_num(np.clip(corr, 0, None)) * (1 - np.eye(len(stations)))
CORR_T = torch.tensor(corr, dtype=torch.float32, device=DEVICE)
print("mean correlation between boxes:", round(float(corr[corr > 0].mean()), 2))
"""

CHECK_CELL = """
# check: every baseline builds and gives 12 outputs per station (27- and 32-node graphs)
for name in VARIANTS:
    model = make_model(name).to(DEVICE)
    for idx in (train_idx, all_idx):
        d_, b_ = geometry(lat[idx], lon[idx])
        out = model(make_batch(train_pairs[:2], torch.tensor(idx, device=DEVICE)), d_, b_)
        assert out["y"].shape == (2, len(idx), 2 * H) and torch.isfinite(out["y"]).all()
    print(name, "| parameters:", sum(p.numel() for p in model.parameters()))
    del model
"""

MAIN = """
# train every baseline (final model only: val / test are out-of-sample by construction), then forecast every box
# at every val / test hour: training stations on the 27-node graph, hold-out stations by joining the 32-node graph
check = []
rows_out = {u: np.flatnonzero(np.isin(grids[u]["split"], ["val", "test"]) & (np.arange(len(grids[u]["ts"])) >= 23)
                              & (np.arange(len(grids[u]["ts"])) < len(grids[u]["ts"]) - H)) for u in range(3)}
if SMOKE:
    rows_out = {u: r[:300] for u, r in rows_out.items()}
for run in VARIANTS:
    if time.time() - NOTEBOOK_START > 10.5 * 3600:
        print("time budget reached, skipped:", run)
        continue
    start = time.time()
    model, history, best = train_teacher(run, train_pairs)
    saved = {}
    for u in range(3):
        pairs = torch.tensor(np.column_stack([np.full(len(rows_out[u]), u), rows_out[u]]), device=DEVICE)
        P = np.full((len(rows_out[u]), len(stations), 6), np.nan, np.float32)
        P[:, train_idx] = station_forecast(model, pairs, train_idx)
        P[:, HOLD_IDX] = station_forecast(model, pairs, ALL_IDX)[:, HOLD_IDX]
        saved[f"rows{u}"], saved[f"P{u}"] = rows_out[u], P.astype(np.float16)
    np.savez_compressed(OUT / f"graph_preds_{run}.npz", **saved)
    test_check = sample_pairs("test", train_idx)[::5][: 64 if SMOKE else None]
    p = predict(model, test_check, train_idx)
    skill = 100 * (1 - np.sqrt((((p["y_hat"] - p["y"]) ** 2) * p["y_mask"]).sum() / ((p["y"] ** 2) * p["y_mask"]).sum()))
    check.append(dict(run=run, params=sum(q.numel() for q in model.parameters()), val_rmse=best, epochs=len(history),
                      test_skill_1to6h=round(float(skill), 2), minutes=round((time.time() - start) / 60, 1)))
    print(check[-1], flush=True)
    pd.DataFrame(check).to_csv(OUT / "basegraph_check.csv", index=False)
    del model
    torch.cuda.empty_cache()
print("total minutes:", round((time.time() - NOTEBOOK_START) / 60))
"""


def build(smoke, group=None):
    group = group or GROUP
    C = nb04_cells()
    cells = C[:38]
    if smoke:
        cells[4] = patch(cells[4], "SMOKE = not ON_KAGGLE", "SMOKE = True")
    cells[0] = md("# Baselines phase 2: graph forecasters from the literature on the same data as V5-FINAL")
    cells[6] = code(RUNS_CELL.replace("__VARIANTS__", repr(GROUPS[group])))
    train = patch(C[43], 'model = Teacher(*RUNS[run]["switches"]).to(DEVICE)', "model = make_model(run).to(DEVICE)")
    return notebook(cells + [code(MODELS), code(CORR_CELL), code(CHECK_CELL)] + C[39:43] + [train] +
                    [code(pc.STATION_FORECAST), code(MAIN)])
