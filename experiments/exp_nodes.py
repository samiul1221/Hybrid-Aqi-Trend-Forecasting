# Experiment 14 (CPU): how many nodes does a city need for the regional broadcast?
# The cloud's regional forecast (LightGBM, E6) and the regional level R are built from only K reporting nodes
# (a nested random subset of the 27 training stations: the 5 are inside the 10, the 10 inside the 15, ...).
# EVERY box still receives that broadcast and is scored as before (seen = 27 training stations, unseen = 5 hold-out).
# Arms (all = E6 split-res box model, 200 k windows, 3 seeds; only the broadcast changes):
#   ctx   box alone (reference)        n5, n10, n15   broadcast from K nodes        n27   all nodes (= E6 split-res)
# Keep rule (fixed before the run, docs/EXPERIMENTS.md section 7): at 10 nodes the box keeps >= half of the full gain,
#   i.e. RMSE change (n10 vs ctx) <= 0.5 x RMSE change (n27 vs ctx), on seen AND unseen stations.
# Limitation: one random subset per K (not averaged over many draws).
from nb import nb04_cells, code, md, notebook
import exp_student as es
import exp_split as sp
import exp_memory as em

GPU = False
DATASETS = ["samiulseikh/aqi-features"]

NODES = """
# the regional broadcast rebuilt from K nodes only: same features, targets and folds as the CLOUD cell, but over `net`
NODE_COUNTS = [5, 10, 15, len(TRAIN_ST)]
ORDER = np.random.default_rng(0).permutation(TRAIN_ST)        # nested subsets: the first K of one random order

def broadcast(net):
    r25 = {u: np.nanmean(S25[u][:, net], 1) for u in range(3)}
    r10 = {u: np.nanmean(S10[u][:, net], 1) for u in range(3)}
    logpm = np.log1p(grids[0]["pm"][:, net])                   # truth of the K nodes: regional TARGET only
    target = np.full((T_ALL, 6), np.nan)
    for j, (p, h) in enumerate(OUTPUTS):
        target[:-h, j] = np.nanmean(logpm[h:, :, p] - logpm[:-h, :, p], 1)
    tab = {}
    for u in range(3):
        cols = {}
        for name, R in (("r25", r25[u]), ("r10", r10[u])):
            for k in (0, 1, 2, 3, 6, 12, 23):
                cols[f"{name}_l{k}"] = lagged(R, k)
            cols[f"{name}_d1"], cols[f"{name}_d3"] = R - lagged(R, 1), R - lagged(R, 3)
        for name in ("rh", "t", "mq7_n", "wind_u", "wind_v"):
            cols[f"reg_{name}"] = np.nanmean(sensor(u, name)[:, net], 1)
        for k, name in enumerate(("e_t", "e_rh", "e_p", "e_u", "e_v", "e_rain", "e_sw")):
            cols[name] = np.nanmean(W[:, net, k], 1)
        for name in ("hod_sin", "hod_cos", "doy_sin", "doy_cos", "dow_sin", "dow_cos"):
            cols[name] = grids[u]["X"][:, 0, FEATURES.index(name)]
        tab[u] = pd.DataFrame(cols)
    rhat = {u: np.full((T_ALL, 6), np.nan, np.float32) for u in range(3)}
    for j in range(6):
        def fit(hours):
            x = pd.concat([tab[u].iloc[hours] for u in range(3)])
            y = np.concatenate([target[hours, j]] * 3)
            ok = np.isfinite(y)
            return lgb.train(PARAMS, lgb.Dataset(x[ok], y[ok]), 300 if not SMOKE else 10)
        for fold in FOLDS:                                     # out-of-fold for the training years, as in CLOUD
            held = is_train & np.isin(YEAR, fold)
            m = fit(np.flatnonzero(is_train & ~held))
            for u in range(3):
                rhat[u][held, j] = m.predict(tab[u][held])
        m = fit(np.flatnonzero(is_train))
        for u in range(3):
            rhat[u][~is_train, j] = m.predict(tab[u][~is_train])
    return rhat, r25, r10, target

node_rows = []
for K in NODE_COUNTS:
    net = np.sort(ORDER[:K])
    rhat, r25, r10, target = broadcast(net)
    for j in range(6):                                        # quality of this broadcast vs the FULL-network regional change
        ok = (SPLIT == "test") & np.isfinite(TARGET[:, j]) & np.isfinite(rhat[0][:, j])
        node_rows.append(dict(nodes=K, output=j, skill_vs_full_target=100 * (1 - np.sqrt(np.mean((rhat[0][ok, j] - TARGET[ok, j]) ** 2) / np.mean(TARGET[ok, j] ** 2)))))
    for s in (train, val, test, unseen):                      # side inputs of every window for this K
        f, rh = np.zeros((len(s["row"]), 8), np.float32), np.zeros((len(s["row"]), 6), np.float32)
        for u in range(3):
            k = s["unit"] == u
            r, i = s["row"][k], s["station"][k]
            rh[k] = np.nan_to_num(rhat[u][r])
            f[k] = np.nan_to_num(np.column_stack([rhat[u][r] * 3, r25[u][r] - S25[u][r, i], r10[u][r] - S10[u][r, i]]))
        s[f"split_n{K}"], s[f"rhat_n{K}"] = f, rh
    print("nodes", K, "->", [int(x) for x in net][:10], "...", flush=True)
node_q = pd.DataFrame(node_rows)
node_q.to_csv(OUT / "broadcast_quality.csv", index=False)
print(node_q.groupby("nodes").skill_vs_full_target.mean().round(2).to_string())
"""

ARMS = """ARMS = {"ctx": ([], False, "huber"), "n5": (["split_n5"], True, "huber"), "n10": (["split_n10"], True, "huber"),
        "n15": (["split_n15"], True, "huber"), "n27": ([f"split_n{len(TRAIN_ST)}"], True, "huber")}"""

PAIRS = """PAIRS = [("n5", "ctx"), ("n10", "ctx"), ("n15", "ctx"), ("n27", "ctx"), ("n10", "n27"), ("n5", "n27")]"""

VERDICT = """
# keep rule: at 10 nodes >= half of the full gain over ctx, seen AND unseen
g = tests.set_index(["A", "B", "stations"]).rmse_change_pct
keep = all(g[("n10", "ctx", s)] <= 0.5 * g[("n27", "ctx", s)] < 0 for s in ("seen", "unseen"))
print("VERDICT:", "10 nodes keep >= half of the gain" if keep else "10 nodes keep LESS than half of the gain")
pd.DataFrame([dict(rule="n10 vs ctx <= 0.5 x (n27 vs ctx), seen and unseen", passed=keep)]).to_csv(OUT / "verdict.csv", index=False)
"""


def swap(text, old, new):
    assert text.count(old) == 1, old[:60]
    return text.replace(old, new)


def build(smoke):
    nb4 = nb04_cells()
    setup = es.SETUP.replace("SMOKE = False", "SMOKE = True") if smoke else es.SETUP
    setup = setup.replace('Path("../data/6_experiments/student")', 'Path("../data/6_experiments/nodes")')
    old_arms = sp.MODEL[sp.MODEL.index("ARMS = {"):sp.MODEL.index("def build")]
    model = swap(sp.MODEL, old_arms, ARMS + "\n\n")
    model = swap(model, '([s["rhat"]] if residual else [])', '([s["rhat_" + sides[0][len("split_"):]]] if residual else [])')
    run = sp.RUN.replace("split_results.csv", "results.csv")
    cells = [md("# Experiment 14: how many nodes does the regional broadcast need?"),
             code(setup), nb4[76], nb4[79], code(es.DATA), nb4[82], code(es.SIDE), nb4[85], nb4[86], nb4[87],
             code(sp.REGION), code(sp.CLOUD), code(sp.DENOISE), code(NODES), code(model), code(run),
             code(PAIRS + em.SUMMARY), code(VERDICT)]
    return notebook([dict(c) for c in cells])
