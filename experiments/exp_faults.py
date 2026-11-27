# Experiment 13 (CPU): does the box model survive a faulty PM sensor?
# Consensus (E6) and node memory (E8) both read the box's OWN PM history, so a bad PM sensor may now hurt more than
# in the plain box model. Faults are written into the box's PM channels (ln_pm25, ln_pm10, ln_pm1, coarse_ratio,
# aqi_now, pm_mask) of the grids, so EVERY input (24 h window, ctx, consensus, memory, region-minus-own gap) sees them:
#   stuck    all PM channels frozen at their value when the fault started
#   drift    the sensor reads 30 % high: ln(1 + 1.3 (e^v - 1))   (aqi_now left as it was: TODO_VERIFY its formula)
#   spike    20 % of the fault hours read 5x too high
#   dead     no reading: PM channels 0 and pm_mask 0 (how the grids store a missing reading)
# Durations 6 h, 24 h, 7 days. Each station gets its own episodes (random offset, one every duration + 14 days), so only
# a few nodes are faulty at the same time; the regional level R is recomputed from the faulty sensors, the cloud's
# regional forecast is NOT re-run (limitation: one bad node of 27 moves the LightGBM inputs very little).
# Arms (E8 setup, 200 k windows, 3 seeds): ctx, b0 (split-res + consensus), mem (b0 + node memory), and
#   mem-aug  = mem trained on grids that also contain random faults (all 4 kinds, ~10 % of training hours).
# Scored on the test windows whose base hour lies inside a fault episode; "loss" = skill on the same windows without
# the fault minus skill with it. Keep rule (fixed before the run, docs/EXPERIMENTS.md section 7): mem loses less
# skill than ctx, averaged over the 12 fault cases, on seen AND unseen stations. Not done here: the virtual-sensor
# fallback for a dead sensor (idea 14).
from nb import nb04_cells, code, md, notebook
import exp_student as es
import exp_split as sp
import exp_memory as em

GPU = False
DATASETS = ["samiulseikh/aqi-features"]

FAULTS = """
# fault injection into copies of the grids, and a rebuild of every network quantity that reads the box's own PM
PM_CH = [FEATURES.index(f) for f in ("ln_pm25", "ln_pm10", "ln_pm1")]
ALL_PM_CH = PM_CH + [FEATURES.index(f) for f in ("coarse_ratio", "aqi_now", "pm_mask")]
CLEAN_X = {u: grids[u]["X"] for u in range(3)}

def episodes(D, hours_ok, seed, gap=14 * 24):
    # active[t, i] = station i is faulty at hour t; start[t, i] = first hour of that episode
    rng = np.random.default_rng(seed)
    active, start = np.zeros((T_ALL, NS), bool), np.full((T_ALL, NS), -1)
    for i in range(NS):
        for s0 in range(int(rng.integers(0, D + gap)), T_ALL, D + gap):
            active[s0:s0 + D, i], start[s0:s0 + D, i] = True, s0
    active &= hours_ok[:, None]
    return active, np.where(active, start, -1)

def corrupt(X, kind, active, start, seed=0):
    X = X.copy()
    t, i = np.nonzero(active)
    if kind == "stuck":
        for c in ALL_PM_CH:
            frozen = X[start[t, i], i, c]
            X[t, i, c] = np.where(np.isfinite(frozen), frozen, X[t, i, c])
    elif kind == "drift":
        for c in PM_CH:
            X[t, i, c] = np.log1p(1.3 * np.expm1(X[t, i, c]))
    elif kind == "spike":
        k = np.random.default_rng(seed).random(len(t)) < 0.2
        for c in PM_CH:
            X[t[k], i[k], c] = np.log1p(5 * np.expm1(X[t[k], i[k], c]))
    elif kind == "dead":
        for c in ALL_PM_CH:
            X[t, i, c] = 0.0
    return X

def set_network(Xs):
    # put these grids in place and recompute what the REGION / DENOISE / MEMORY cells derived from the box's own PM
    global S25, S10, R25, R10, DEN, MEM
    for u in range(3):
        grids[u]["X"] = Xs[u]
    S25 = {u: sensor(u, "ln_pm25") for u in range(3)}
    S10 = {u: sensor(u, "ln_pm10") for u in range(3)}
    R25 = {u: np.nanmean(S25[u][:, TRAIN_ST], 1) for u in range(3)}
    R10 = {u: np.nanmean(S10[u][:, TRAIN_ST], 1) for u in range(3)}
    DEN, MEM = {}, {}
    for u in range(3):
        off = pd.DataFrame(S25[u] - R25[u][:, None]).ewm(halflife=24, ignore_na=True).mean().shift(1).to_numpy()
        DEN[u] = R25[u][:, None] + off
        o25, o10 = S25[u] - R25[u][:, None], S10[u] - R10[u][:, None]
        MEM[u] = (o25, o10, usual(o25), usual(o10))

def full_set(w):
    # a window set built from whatever grids are in place now, with every side input
    s = normalise(make_set(w.reset_index(drop=True)))
    s.update(net_features(s))
    s["base"], s["w"] = base_pm(s), np.ones((len(w), 6), np.float32)
    s["mem"] = mem_features(s)
    return s
"""

ARMS = """ARMS = {"ctx": ([], False, "huber"), "b0": (["split", "den"], True, "huber"), "mem": (["split", "den", "mem"], True, "huber"),
        "mem-aug": (["split", "den", "mem"], True, "huber")}"""

RUN = """
# fault-augmented training set for mem-aug: the 4 kinds on separate random 48 h episodes (~2.5 % of hours each)
is_tr = SPLIT == "train"
aug_X = {}
for u in range(3):
    X = CLEAN_X[u]
    for k, kind in enumerate(("stuck", "drift", "spike", "dead")):
        act, st0 = episodes(48, is_tr, seed=100 + 10 * u + k, gap=4 * 14 * 24)
        X = corrupt(X, kind, act, st0, seed=k)
    aug_X[u] = X
set_network(aug_X)
train_aug = full_set(train_w)
set_network(CLEAN_X)
print("augmented training set ready:", train_aug["x"].shape, flush=True)

# train every arm x seed on clean (or augmented) data; keep the models for the fault scoring
def skill(p, s):
    return 100 * (1 - np.sqrt(((p - s["y"]) ** 2).mean() / (s["y"] ** 2).mean()))
MODELS, rows = {}, []
clean_train = train
for seed in SEEDS:
    for arm in ARMS:
        if time.time() - NOTEBOOK_START > 9 * 3600:
            continue
        train = train_aug if arm == "mem-aug" else clean_train      # build / train_arm read the global `train`
        MODELS[(arm, seed)] = train_arm(arm, seed)
        for name, s in (("seen", test), ("unseen", unseen)):
            p = MODELS[(arm, seed)].predict(inputs_of(arm, s), batch_size=4096, verbose=0)
            rows.append(dict(arm=arm, seed=seed, stations=name, fault="none", hours=0, skill=skill(p, s)))
        print(rows[-2], flush=True)
train = clean_train

# fault scoring: windows whose base hour is inside an episode; the same windows without the fault as the reference
is_te = SPLIT == "test"
for D in (6, 24, 168):
    for kind in ("stuck", "drift", "spike", "dead"):
        act = {u: episodes(D, is_te, seed=7 + u) for u in range(3)}
        hits = {name: w[[bool(act[u][0][r, i]) for u, r, i in zip(w.unit, w.row, w.station)]]
                for name, w in (("seen", test_w), ("unseen", unseen_w))}
        if SMOKE:
            hits = {k: v.head(500) for k, v in hits.items()}
        set_network({u: corrupt(CLEAN_X[u], kind, *act[u], seed=D) for u in range(3)})
        bads = {k: full_set(v) for k, v in hits.items()}
        set_network(CLEAN_X)
        goods = {k: full_set(v) for k, v in hits.items()}
        for name, hit in hits.items():
            bad, good = bads[name], goods[name]
            for (arm, seed), model in MODELS.items():
                p_bad = model.predict(inputs_of(arm, bad), batch_size=4096, verbose=0)
                p_good = model.predict(inputs_of(arm, good), batch_size=4096, verbose=0)
                rows.append(dict(arm=arm, seed=seed, stations=name, fault=kind, hours=D, n=len(hit),
                                 skill=skill(p_bad, bad), clean_skill=skill(p_good, good)))
        print(D, kind, "done", round((time.time() - NOTEBOOK_START) / 60), "min", flush=True)
        pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)
"""

SUMMARY = """
# skill loss per arm and fault (mean over seeds), and the keep rule
res = pd.DataFrame(rows)
f = res[res.fault != "none"].assign(loss=lambda d: d.clean_skill - d.skill)
table = f.groupby(["stations", "fault", "hours", "arm"]).loss.mean().unstack("arm").round(2)
print("skill points lost to the fault (smaller = more robust)")
print(table.to_string())
table.to_csv(OUT / "fault_loss.csv")
mean_loss = f.groupby(["stations", "arm"]).loss.mean().unstack("arm")
print(mean_loss.round(2).to_string())
keep = all(mean_loss.loc[s, "mem"] <= mean_loss.loc[s, "ctx"] for s in ("seen", "unseen"))
print("VERDICT:", "mem is at least as robust as ctx" if keep else "mem loses MORE skill than ctx under faults")
pd.DataFrame([dict(rule="mean fault loss mem <= ctx, seen and unseen", passed=keep,
                   aug_helps=bool(all(mean_loss.loc[s, "mem-aug"] < mean_loss.loc[s, "mem"] for s in ("seen", "unseen"))))]).to_csv(OUT / "verdict.csv", index=False)
"""


def build(smoke):
    nb4 = nb04_cells()
    setup = es.SETUP.replace("SMOKE = False", "SMOKE = True") if smoke else es.SETUP
    setup = setup.replace('Path("../data/6_experiments/student")', 'Path("../data/6_experiments/faults")')
    old_arms = sp.MODEL[sp.MODEL.index("ARMS = {"):sp.MODEL.index("def build")]
    model = em.swap(sp.MODEL, old_arms, ARMS + "\n\n")
    cells = [md("# Experiment 13: fault robustness of the box model (stuck, drift, spike, dead PM sensor)"),
             code(setup), nb4[76], nb4[79], code(es.DATA), nb4[82], code(es.SIDE), nb4[85], nb4[86], nb4[87],
             code(sp.REGION), code(sp.CLOUD), code(sp.DENOISE), code(em.MEMORY), code(FAULTS), code(model),
             code(RUN), code(SUMMARY)]
    return notebook([dict(c) for c in cells])
