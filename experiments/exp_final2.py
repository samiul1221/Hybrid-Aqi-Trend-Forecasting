# Final combined experiment (GPU, data v2): the proposed box model with every change that passed, in one run.
#   - 1 M training windows (E10 / E11), node memory + consensus (E8), fault-augmented training (E13)
#   - regional broadcast = LightGBM stacked on the cloud graph model's regional forecast (E11b), the graph forecast
#     re-made on data v2 (exp_gnnreg, fair version: no future weather), out-of-fold
# Arms (3 seeds, same 1 M windows, same test windows as E6-E16):
#   ctx            box alone (what the two-model box falls back to when the broadcast is older than the hour, E12)
#   mem-lgb        E11's best model (old broadcast source): re-measured on data v2 = the check of the leak fix
#   mem-stack      + the new broadcast source
#   mem-stack-aug  + fault-augmented training = THE PROPOSED BOX MODEL
# PRE-REGISTERED (written before the run):
#   headline   mem-stack-aug vs ctx <= -3 % RMSE with a 95 % CI below 0 on seen AND unseen stations
#   leak check mem-lgb within 0.3 skill points of E11 (19.60 seen / 21.56 unseen, data v1) -> earlier results stand
#   source     mem-stack vs mem-lgb: CI below 0 on seen and unseen (E11b's gain survives with memory + 1 M windows)
#   aug cost   reported only (E13: about -0.5 skill on clean data)
# Saves the forecasts (val, test seen, test unseen; mean over seeds) for E15b (box severe-event scores, conformal
# intervals, reconciliation) and per-station results: final_preds.npz.
from nb import nb04_cells, code, md, notebook
import exp_student as es
import exp_split as sp
import exp_memory as em
import exp_faults as ef
import exp_final as e11

GPU = True
DATASETS = ["samiulseikh/aqi-features"]
KERNELS = ["samiulseikh/aqi-exp-gnnreg"]

STACK = """
# the new broadcast source: LightGBM on the regional table + the graph model's 6 regional forecasts, out-of-fold
gnn_file = next(Path("/kaggle/input").rglob("gnn_regional.npz")) if ON_KAGGLE else Path("../data/6_experiments/gnnreg/gnn_regional.npz")
gz = np.load(gnn_file)
assert (gz["ts"] == g0["ts"]).all() and (gz["split"] == g0["split"]).all(), "graph forecasts are not aligned with the grids"
GREG = {u: gz[f"G{u}"].astype(np.float32) for u in range(3)}
print("graph forecasts filled:", [round(float(np.isfinite(GREG[u][:, 0]).mean()), 3) for u in range(3)])
TABS = {u: pd.concat([TAB[u], pd.DataFrame(GREG[u], columns=[f"g{j}" for j in range(6)])], axis=1) for u in range(3)}
STK = {u: np.full((T_ALL, len(OUTPUTS)), np.nan, np.float32) for u in range(3)}
for j in range(len(OUTPUTS)):
    def fit_stack(hours):
        x = pd.concat([TABS[u].iloc[hours] for u in range(3)])
        y = np.concatenate([TARGET[hours, j]] * 3)
        ok = np.isfinite(y)
        return lgb.train(PARAMS, lgb.Dataset(x[ok], y[ok]), 300 if not SMOKE else 10)
    for fold in FOLDS:
        held = is_train & np.isin(YEAR, fold)
        m = fit_stack(np.flatnonzero(is_train & ~held))
        for u in range(3):
            STK[u][held, j] = m.predict(TABS[u][held])
    m = fit_stack(np.flatnonzero(is_train))
    for u in range(3):
        STK[u][~is_train, j] = m.predict(TABS[u][~is_train])
for name, src in (("lgb", RHAT), ("stack", STK)):
    sk = [100 * (1 - np.sqrt(np.nanmean((src[0][:, j] - TARGET[:, j])[SPLIT == "test"] ** 2) / np.nanmean(TARGET[SPLIT == "test", j] ** 2))) for j in range(6)]
    print(f"regional skill on test, {name}: {np.mean(sk):.2f}")

def stack_features(s):
    f, rh = np.zeros((len(s["row"]), 8), np.float32), np.zeros((len(s["row"]), 6), np.float32)
    for u in range(3):
        k = s["unit"] == u
        r, i = s["row"][k], s["station"][k]
        rh[k] = np.nan_to_num(STK[u][r])
        f[k] = np.nan_to_num(np.column_stack([STK[u][r] * 3, R25[u][r] - S25[u][r, i], R10[u][r] - S10[u][r, i]]))
    return f, rh

for s in (train, val, test, unseen):                      # (the memory features were made by the MEMORY cell)
    s["split_stack"], s["rhat_stack"] = stack_features(s)
"""

AUG = """
# fault-augmented copy of the 1 M training windows (E13 recipe: 4 kinds on separate random 48 h episodes)
is_tr = SPLIT == "train"
aug_X = {}
for u in range(3):
    X = CLEAN_X[u]
    for k, kind in enumerate(("stuck", "drift", "spike", "dead")):
        act, st0 = episodes(48, is_tr, seed=100 + 10 * u + k, gap=4 * 14 * 24)
        X = corrupt(X, kind, act, st0, seed=k)
    aug_X[u] = X
set_network(aug_X)
train_aug = full_set(big_w)
train_aug["split_stack"], train_aug["rhat_stack"] = stack_features(train_aug)
set_network(CLEAN_X)
del aug_X
gc.collect()
print("augmented training set:", train_aug["x"].shape, flush=True)
"""

ARMS = """ARMS = {"ctx": ([], False, "huber"), "mem-lgb": (["split", "den", "mem"], True, "huber"),
        "mem-stack": (["split_stack", "den", "mem"], True, "huber"), "mem-stack-aug": (["split_stack", "den", "mem"], True, "huber")}"""

RUN = """
# train every arm x seed (mem-stack-aug on the augmented windows); forecasts of val, test seen and test unseen kept
rows, preds = [], {}
clean_train = train
for seed in SEEDS:
    for arm in ARMS:
        if time.time() - NOTEBOOK_START > 11 * 3600:
            continue
        start = time.time()
        train = train_aug if arm == "mem-stack-aug" else clean_train     # build / train_arm read the global `train`
        model = train_arm(arm, seed)
        for name, s in (("val", val), ("seen", test), ("unseen", unseen)):
            p = model.predict(inputs_of(arm, s), batch_size=4096, verbose=0)
            preds[(arm, seed, name)] = p
            if name != "val":
                rows.append(dict(arm=arm, seed=seed, stations=name, minutes=round((time.time() - start) / 60, 1), **metrics(p, s)))
        print(rows[-2], flush=True)
        pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)
        del model
        gc.collect()
train = clean_train
"""

PAIRS = """PAIRS = [("mem-stack-aug", "ctx"), ("mem-stack", "ctx"), ("mem-lgb", "ctx"), ("mem-stack", "mem-lgb"), ("mem-stack-aug", "mem-stack")]"""

VERDICT = """
# the pre-registered checks
g = tests.set_index(["A", "B", "stations"])
res = pd.DataFrame(rows)
mean = res.groupby(["arm", "stations"]).skill.mean()
checks = [
    dict(check="headline: mem-stack-aug vs ctx <= -3 %, CI < 0, seen and unseen",
         passed=bool(all(g.loc[("mem-stack-aug", "ctx", s), "rmse_change_pct"] <= -3 and g.loc[("mem-stack-aug", "ctx", s), "ci_high"] < 0 for s in ("seen", "unseen")))),
    dict(check="leak fix: mem-lgb within 0.3 skill of E11 (19.60 / 21.56)",
         passed=bool(abs(mean[("mem-lgb", "seen")] - 19.60) < 0.3 and abs(mean[("mem-lgb", "unseen")] - 21.56) < 0.3),
         values=f"{mean[('mem-lgb', 'seen')]:.2f} / {mean[('mem-lgb', 'unseen')]:.2f}"),
    dict(check="source: mem-stack vs mem-lgb CI < 0, seen and unseen",
         passed=bool(all(g.loc[("mem-stack", "mem-lgb", s), "ci_high"] < 0 for s in ("seen", "unseen")))),
]
print(pd.DataFrame(checks).to_string())
pd.DataFrame(checks).to_csv(OUT / "verdict.csv", index=False)

# forecasts for E15b (mean over seeds) + what is needed to score them again outside the notebook
save = {}
for name, s in (("val", val), ("seen", test), ("unseen", unseen)):
    save[f"{name}_y"], save[f"{name}_row"], save[f"{name}_station"], save[f"{name}_unit"] = s["y"], s["row"], s["station"], s["unit"]
    save[f"{name}_base"], save[f"{name}_rhat_stack"] = s["base"], s["rhat_stack"]     # (rhat: for reconciliation)
    for arm in ARMS:
        ps = [preds[k] for k in preds if k[0] == arm and k[2] == name]
        if ps:
            save[f"{name}_{arm}"] = np.mean(ps, axis=0).astype(np.float32)
np.savez_compressed(OUT / "final_preds.npz", **save)
print("saved forecasts:", sorted(save)[:8], "...")
"""


def swap(text, old, new):
    assert text.count(old) == 1, old[:60]
    return text.replace(old, new)


def build(smoke):
    nb4 = nb04_cells()
    setup = es.SETUP.replace("SMOKE = False", "SMOKE = True") if smoke else es.SETUP
    setup = setup.replace('Path("../data/6_experiments/student")', 'Path("../data/6_experiments/final2")')
    old_arms = sp.MODEL[sp.MODEL.index("ARMS = {"):sp.MODEL.index("def build")]
    model = swap(sp.MODEL, old_arms, ARMS + "\n\n")
    model = swap(model, '([s["rhat"]] if residual else [])', '([s["rhat_stack"] if "split_stack" in sides else s["rhat"]] if residual else [])')
    big = e11.BIG.replace("train = normalise(make_set(big_w))", "train = normalise(make_set(big_w))   # (big_w is kept for the augmented copy)")
    metrics = sp.RUN[:sp.RUN.index("rows, preds = [], {}")]
    cells = [md("# Final combined run: memory + consensus + stacked GNN broadcast + fault-augmented training, 1 M windows"),
             code(setup), nb4[76], nb4[79], code(es.DATA), nb4[82], code(es.SIDE), code(big), nb4[85], nb4[86], nb4[87],
             code(sp.REGION), code(sp.CLOUD), code(sp.DENOISE), code(em.MEMORY), code(STACK), code(ef.FAULTS), code(AUG),
             code(model), code(metrics + RUN), code(PAIRS + em.SUMMARY), code(VERDICT)]
    return notebook([dict(c) for c in cells])
