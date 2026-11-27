# Baselines, phase 3 (GPU, data v2): the OFFICIAL TransNet code (Dimri et al., npj Clean Air 2026; MIT licence;
# github.com/rijul01/TransNet, commit cfebf7b, files copied unchanged into experiments/transnet_official/) on our data.
# The model classes (graph, DirectionalWeights, GraphProcessor, TransNet, custom_loss) are pasted VERBATIM from those
# files. Changes, all needed to run it fairly on our task (none touches the model's equations):
#   1. two methods re-written WITHOUT Python loops, same maths (checked equal to the official ones in
#      experiments/check_transnet.py): the per-node softmax of DirectionalWeights and the per-channel linear solve of
#      the diffusion step (the official one runs ~19 000 tiny solves per batch); K is detached there exactly like the
#      official K[c].item()
#   2. output 72 PM2.5 hours -> our 12 outputs (change of ln PM2.5 and PM10, +1..+6 h; +1..+3 h scored)
#   3. inputs: the same 43 slots as their preprocessing.py, built CAUSALLY from what our models may see (box sensors,
#      ERA5 of hours <= t, ERA5 mixing height). Their preprocessing decomposes each WHOLE series with VMD, fits scalers /
#      PCA on all years and fills gaps with future values; that leaks the future, so: VMD modes -> causal EMA bands of
#      the box's PM2.5 (6 bands that add up to the series), pollutant PCA -> PCA of the box's PM + gas sensors fitted on
#      the training years, scalers -> training years / stations only, gaps -> 0 after scaling. True PM: target only.
#   4. missing targets are left out of the loss (they gap-filled targets)
# Two arms: "transnet-official" = their training recipe (loss -IOA, Adamax lr 0.01, wd 5e-4, batch 32, plateau
# patience 3 x0.2, early stop on val MAE patience 5); "transnet-huber" = their model with OUR recipe (Huber, AdamW 1e-3,
# batch 64, early stop on val RMSE), to tell "the model" from "the way it was trained". Same training data, same
# epochs budget (20 000 random hours per epoch, max 40) as phase 2. Hold-out boxes join the 32-node graph at test.
# Output: graph_preds_<arm>.npz (same format as phase 2) + transnet_check.csv
import ast
from pathlib import Path
from nb import nb04_cells, code, md, patch, notebook

GPU = True
DATASETS = ["samiulseikh/aqi-features", "samiulseikh/aqi-blh"]
OFFICIAL = Path(__file__).resolve().parent / "transnet_official"
ARMS = ["transnet-official", "transnet-huber"]


def official_classes():                       # the official class definitions, verbatim, in file order
    out = []
    for fname, names in (("graph.py", ["graph"]),
                         ("TransNet_train.py", ["DirectionalWeights", "GraphProcessor", "TransNet", "custom_loss"])):
        src = (OFFICIAL / fname).read_text(encoding="utf-8")
        for node in ast.parse(src).body:
            if isinstance(node, ast.ClassDef) and node.name in names:
                out.append(ast.get_source_segment(src, node))
    assert len(out) == 5
    return out


OFFICIAL_HEAD = """
# the OFFICIAL TransNet classes (pasted verbatim below from experiments/transnet_official/, MIT licence, commit cfebf7b)
# their only outside helpers, written out: scipy's distance.cdist (euclidean) and PyG's dense_to_sparse
class distance:
    @staticmethod
    def cdist(a, b, metric):
        assert metric == "euclidean"
        return np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))


def dense_to_sparse(adj):
    index = adj.nonzero().t()
    return index, adj[index[0], index[1]]
"""

FAST = """
# change 1: the two official methods without Python loops (same maths; experiments/check_transnet.py compares them)
def group_softmax(v, group, n):                 # softmax of v[b, e] over the edges e that share group[e]
    idx = group[None].expand_as(v)
    top = torch.full((v.shape[0], n), float("-inf"), device=v.device, dtype=v.dtype).scatter_reduce(1, idx, v, "amax")
    e = torch.exp(v - top.gather(1, idx))
    return e / torch.zeros_like(top).scatter_add(1, idx, e).gather(1, idx)


class FastDirectionalWeights(DirectionalWeights):
    def forward(self, node_features, edge_index, num_nodes):
        src, dst = edge_index[0, 0], edge_index[0, 1]                # the same graph for every sample of the batch
        Ui, Uj = node_features[:, src], node_features[:, dst]
        Zij = self.A3(F.relu(self.A1(Ui) + self.A2(Uj)))
        Zji = self.A3(F.relu(self.A1(Uj) + self.A2(Ui)))
        Vij = F.relu(self.A4(Zij - Zji)).squeeze(-1)
        Vji = F.relu(self.A4(-Zij + Zji)).squeeze(-1)
        return group_softmax(Vij, src, num_nodes), group_softmax(Vji, dst, num_nodes)


class FastTransNet(TransNet):
    def compute_diffusion_term(self, u_state, edge_index, edge_weight, G, K, h):
        u_state, edge_weight, K = u_state.float(), edge_weight.float(), K.float().detach()   # official: K[c].item()
        B, C, N = u_state.shape
        i, j = edge_index[0, 0].long(), edge_index[0, 1].long()
        adj = torch.zeros(B, N, N, device=u_state.device)
        adj[:, i, j] = edge_weight                                   # same two writes as graph.get_normalized_laplacian
        adj[:, j, i] = edge_weight
        d = (adj.sum(-1) + 1e-10) ** -0.5
        eye = torch.eye(N, device=u_state.device)
        lap = eye - d[:, :, None] * adj * d[:, None, :]
        M = eye + h * K[:C, None, None][None] * lap[:, None] + 1e-6 * eye                   # [B, C, N, N]
        # ponytail: solved on the CPU (Kaggle's torch has no GPU kernel for batched solve on its P100); tiny 27x27
        # systems, gradients flow across devices; move back to the GPU if a newer torch / GPU supports it
        return torch.linalg.solve(M.cpu(), u_state.unsqueeze(-1).cpu()).squeeze(-1).to(u_state.device)


def make_transnet(idx):                         # official constructor values (train_distributed.py), output -> 12
    m = TransNet(input_features=43, n_stations=len(idx), seq_length=24, pred_length=72, L=1, state_dim=64, hist_dim=64)
    c = m.g_out[0].out_features
    m.g_out[2], m.g_out[3] = nn.Linear(c, 2 * H), nn.LayerNorm(2 * H)        # change 2: our 12 outputs
    m.directional_weights.__class__ = FastDirectionalWeights
    m.__class__ = FastTransNet
    m.initialize_graph_processor(lat[idx], lon[idx])
    return m


def use_graph(m, idx):                          # the 27 training boxes, or all 32 (hold-out boxes join at test)
    m.n_stations = len(idx)
    m.initialize_graph_processor(lat[idx], lon[idx])
"""

FEATURES = """
# change 3: their 43 input slots, CAUSAL, from box sensors + ERA5 (hours <= t) + ERA5 mixing height; true PM never
blh = np.load(next(Path("/kaggle/input").rglob("blh.npz")) if ON_KAGGLE else FEAT / "blh.npz")["H"]      # [hour, 32] m


def positional_encoding(geo_coords, L):         # verbatim from their preprocessing.py
    lat = geo_coords[:, 0]
    lon = geo_coords[:, 1]
    lat_rad = np.radians(lat)
    lon_rad = np.radians(lon)
    pe_lat = []
    pe_lon = []
    for i in range(L):
        frequency = 2**i * np.pi
        pe_lat.append(np.sin(frequency * lat_rad))
        pe_lat.append(np.cos(frequency * lat_rad))
        pe_lon.append(np.sin(frequency * lon_rad))
        pe_lon.append(np.cos(frequency * lon_rad))
    pe_lat = np.array(pe_lat).T
    pe_lon = np.array(pe_lon).T
    return np.hstack([pe_lat, pe_lon])


PE = positional_encoding(np.column_stack([lat, lon]), 4)                     # [32, 16], their L = 4
month = pd.to_datetime(g0["ts"], unit="s", utc=True).tz_convert("Asia/Kolkata").month.to_numpy()
TRAIN_ROWS = g0["split"] == "train"
BOX_POLLUTANTS = [0, 1, 11, 12, 13, 14]          # ln PM2.5, ln PM10, MQ-7, MQ-135, SGP41 VOC, SGP41 NOx (box sensors)


def tn_grid(g):                                  # [hour, 32, 43] in their feature order
    X, W = g["X"], g["W"]
    T, N = X.shape[:2]
    out = np.zeros((T, N, 43), np.float32)
    u, v = W[..., 3], W[..., 4]
    wd = np.deg2rad(np.degrees(np.arctan2(-u, -v)) % 360)                   # direction the wind comes FROM
    out[..., 0], out[..., 1], out[..., 2], out[..., 3] = u, v, np.cos(wd), np.sin(wd)
    out[..., 4], out[..., 5] = X[..., 15], X[..., 16]                         # hour of day
    out[..., 6], out[..., 7] = np.sin(2 * np.pi * (month - 1) / 12)[:, None], np.cos(2 * np.pi * (month - 1) / 12)[:, None]
    out[..., 8:12] = X[..., 17:21]                                            # weekday, day of year
    out[..., 12:28] = PE[None]
    t, rh, p = W[..., 0], W[..., 1], W[..., 2]
    e = rh / 100 * 6.112 * np.exp(17.67 * t / (t + 243.5))                    # vapour pressure, hPa
    out[..., 28], out[..., 29], out[..., 30], out[..., 31] = blh, t, 0.622 * e / (p - 0.378 * e), W[..., 5]
    out[..., 32] = 0                             # RC (convective rain): our ERA5 rain is total rain, all in RN
    pm = pd.DataFrame(X[..., 0]).ffill(limit=24)                              # box ln PM2.5, gaps <= 24 h held
    ema = [pm] + [pm.ewm(halflife=hl, adjust=False, ignore_na=True).mean() for hl in (3, 6, 12, 24, 72)]
    bands = [ema[5].to_numpy()] + [ema[k].to_numpy() - ema[k + 1].to_numpy() for k in (4, 3, 2, 1, 0)]
    out[..., 33:39] = np.stack(bands, -1)        # "modes" 0..5: slow trend ... fastest; they add up to the series
    for s in range(N):                           # station-wise PCA of the box pollutants, fitted on training years
        z = X[:, s][:, BOX_POLLUTANTS]
        mu, sd = np.nanmean(z[TRAIN_ROWS], 0), np.nanstd(z[TRAIN_ROWS], 0) + 1e-6
        z = np.nan_to_num((z - mu) / sd)
        _, _, vt = np.linalg.svd(z[TRAIN_ROWS], full_matrices=False)
        out[:, s, 39:42] = z @ vt[:3].T
    out[..., 42] = X[..., 0]
    return out


TF = np.stack([tn_grid(grids[u]) for u in range(3)])                          # [unit, hour, 32, 43]
ref = TF[:, TRAIN_ROWS][:, :, train_idx].reshape(-1, 43)
tf_mean, tf_std = np.nanmean(ref, 0), np.nanstd(ref, 0)
tf_std[tf_std < 1e-6] = 1.0
TFG = torch.tensor(np.nan_to_num((TF - tf_mean) / tf_std), dtype=torch.float32, device=DEVICE)
del TF, ref
print("TransNet input grid:", tuple(TFG.shape))


def tn_x(pairs, idx):                            # [batch, 24 hours, stations, 43]
    u, t = pairs[:, 0], pairs[:, 1]
    past = t[:, None] + torch.arange(-23, 1, device=DEVICE)
    return TFG[u[:, None], past][:, :, idx]


def tn_batch(pairs, idx):                        # inputs + targets [batch, 12, stations] (their layout) + mask
    b = make_batch(pairs, idx)
    return tn_x(pairs, idx), b["y"].transpose(1, 2), b["y_mask"].transpose(1, 2)
"""

LOSS = """
# change 4: their custom_loss (MAE and -IOA over the stations) with missing targets left out
def official_loss(pred, y, mask):                # [batch, 12, stations]
    mae = ((pred - y).abs() * mask).sum() / mask.sum().clamp_min(1)
    count = mask.sum(-1, keepdim=True)
    y_mean = (y * mask).sum(-1, keepdim=True) / count.clamp_min(1)
    num = (((pred - y) ** 2) * mask).sum(-1)
    den = ((((pred - y_mean).abs() + (y - y_mean).abs()) ** 2) * mask).sum(-1) + 1e-6
    ioa = 1 - (num / den)[count[..., 0] > 0].mean()
    return mae, -ioa


@torch.no_grad()
def val_scores(model, pairs, idx):               # pooled MAE and RMSE of the ln change over the 12 outputs
    use_graph(model, idx)
    model.eval()
    idx_t = torch.tensor(idx, device=DEVICE)
    ae = se = n = 0.0
    for k in range(0, len(pairs), 64):
        x, y, m = tn_batch(pairs[k:k + 64], idx_t)
        p = model(x)
        ae += ((p - y).abs() * m).sum().item()
        se += (((p - y) ** 2) * m).sum().item()
        n += m.sum().item()
    return ae / n, (se / n) ** 0.5


@torch.no_grad()
def tn_forecast(model, pairs, idx):              # +1..+3 h, PM2.5 and PM10 -> [sample, station, 6]
    use_graph(model, idx)
    model.eval()
    idx_t = torch.tensor(idx, device=DEVICE)
    out = [model(tn_x(pairs[k:k + 64], idx_t)).transpose(1, 2)[:, :, [0, 1, 2, 6, 7, 8]].cpu().numpy()
           for k in range(0, len(pairs), 64)]
    return np.concatenate(out) if out else np.zeros((0, len(idx), 6), np.float32)
"""

CHECK = """
# check: the model builds on the 27- and the 32-node graph and gives [batch, 12, stations]; size
model = make_transnet(train_idx).to(DEVICE)
for idx in (train_idx, all_idx):
    use_graph(model, idx)
    x, y, m = tn_batch(train_pairs[:2], torch.tensor(idx, device=DEVICE))
    p = model(x)
    assert p.shape == y.shape == (2, 2 * H, len(idx)) and torch.isfinite(p).all()
print("TransNet parameters:", sum(q.numel() for q in model.parameters()))
del model
"""

TRAIN = """
# train one arm: the official recipe, or the official model with our recipe
def train_transnet(arm):
    official = arm == "transnet-official"
    torch.manual_seed(42 if official else 0)             # 42 = their seed
    rng = np.random.default_rng(0)
    model = make_transnet(train_idx).to(DEVICE)
    if official:
        opt = torch.optim.Adamax(model.parameters(), lr=0.01, weight_decay=0.0005)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", patience=3, factor=0.2, min_lr=1e-6, threshold=1e-4)
        batch, patience = 32, 5
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=SETTINGS["lr"], weight_decay=SETTINGS["weight_decay"])
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=2, factor=0.5)
        batch, patience = SETTINGS["batch"], SETTINGS["patience"]
    n_val = 64 if SMOKE else 4000
    val_list = val_pairs[np.linspace(0, len(val_pairs) - 1, min(n_val, len(val_pairs))).astype(int)]
    best, best_epoch, best_state, history = float("inf"), 0, None, []
    for epoch in range(SETTINGS["max_epochs"]):
        use_graph(model, train_idx)
        model.train()
        start = time.time()
        chosen = rng.choice(len(train_pairs), size=min(SETTINGS["samples_per_epoch"], len(train_pairs)), replace=False)
        for k in range(0, len(chosen), batch):
            x, y, m = tn_batch(train_pairs[chosen[k:k + batch]], TRAIN_IDX)
            p = model(x)
            if official:
                _, loss = official_loss(p, y, m)                  # their step: ioa.backward() (ioa = -IOA)
            else:
                loss = (F.huber_loss(p, y, reduction="none") * m).sum() / m.sum().clamp_min(1)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        val_mae, val_rmse = val_scores(model, val_list, train_idx)
        score = val_mae if official else val_rmse                 # official: early stopping and plateau on val MAE
        sched.step(score)
        history.append(dict(arm=arm, epoch=epoch, val_mae=round(val_mae, 4), val_rmse=round(val_rmse, 4), seconds=round(time.time() - start)))
        print(history[-1], flush=True)
        if score < best - (1e-4 if official else 0):
            best, best_epoch, best_state = score, epoch, copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= patience or time.time() - NOTEBOOK_START > 10.5 * 3600:
            break
    model.load_state_dict(best_state)
    return model, pd.DataFrame(history)
"""

MAIN = """
# both arms: train, then forecast every box at every val / test hour (hold-out boxes on the 32-node graph)
check = []
rows_out = {u: np.flatnonzero(np.isin(grids[u]["split"], ["val", "test"]) & (np.arange(len(grids[u]["ts"])) >= 23)
                              & (np.arange(len(grids[u]["ts"])) < len(grids[u]["ts"]) - H)) for u in range(3)}
if SMOKE:
    rows_out = {u: r[:200] for u, r in rows_out.items()}
for arm in ARMS:
    if time.time() - NOTEBOOK_START > 9 * 3600:
        print("time budget reached, skipped:", arm)
        continue
    start = time.time()
    model, history = train_transnet(arm)
    saved = {}
    for u in range(3):
        pairs = torch.tensor(np.column_stack([np.full(len(rows_out[u]), u), rows_out[u]]), device=DEVICE)
        P = np.full((len(rows_out[u]), len(stations), 6), np.nan, np.float32)
        P[:, train_idx] = tn_forecast(model, pairs, train_idx)
        P[:, HOLDOUT_COLS] = tn_forecast(model, pairs, all_idx)[:, HOLDOUT_COLS]
        saved[f"rows{u}"], saved[f"P{u}"] = rows_out[u], P.astype(np.float16)
    np.savez_compressed(OUT / f"graph_preds_{arm}.npz", **saved)
    test_mae, test_rmse = val_scores(model, sample_pairs("test", train_idx)[::5][: 64 if SMOKE else None], train_idx)
    check.append(dict(arm=arm, params=sum(q.numel() for q in model.parameters()), epochs=len(history),
                      best_val_mae=history.val_mae.min(), best_val_rmse=history.val_rmse.min(),
                      test_rmse_1to6h=round(test_rmse, 4), minutes=round((time.time() - start) / 60, 1)))
    print(check[-1], flush=True)
    pd.DataFrame(check).to_csv(OUT / "transnet_check.csv", index=False)
    history.to_csv(OUT / f"history_{arm}.csv", index=False)
    del model
    torch.cuda.empty_cache()
print("total minutes:", round((time.time() - NOTEBOOK_START) / 60))
"""


def build(smoke):
    C = nb04_cells()
    cells = C[:19]                                          # setup, data, GPU grids, make_batch, pairs, geometry
    cells[4] = patch(cells[4], "SMOKE = not ON_KAGGLE", "SMOKE = True") if smoke else cells[4]
    cells[0] = md("# Baselines phase 3: the official TransNet code on the same data as V5-FINAL")
    cells[6] = code(f"ARMS = {ARMS!r}")
    official = [code(OFFICIAL_HEAD)] + [code("# official (verbatim)\n" + c) for c in official_classes()]
    return notebook(cells + official + [code(FAST), code(FEATURES), code(LOSS), code(CHECK), code(TRAIN), code(MAIN)])
