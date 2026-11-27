# Experiment 16 (CPU): WHERE should a city put its boxes? Node placement by search (random, greedy, GA, PSO).
# E14: 10 nodes keep ~70 % of the 27-node gain, but those 10 were a random draw. There are C(27, 10) = 8.4 M possible
# sets, too many to try, so this is a search problem. Question: does a metaheuristic (genetic algorithm, particle swarm)
# find a better set than plain random search or a greedy rule, with the SAME number of tries?
#   fitness(set)  = how well a LightGBM regional forecast built from those K nodes predicts the change of the WHOLE city
#                   (mean true change over all 27 training stations), on the VALIDATION year 2024 (unit 0, 100 trees,
#                   every 2nd training hour: a cheap stand-in for the full broadcast of E14)
#   budget        = 225 different sets per method (= exactly what greedy needs for K = 10: 27 + 26 + ... + 18)
#   random        best of 225 random sets
#   greedy        add the node that improves the fitness most, one at a time
#   GA            genetic algorithm: 15 sets x 15 generations, tournament of 3, child = K nodes drawn from both
#                 parents, 50 % chance to swap one node for an outside one, 2 elites kept
#   PSO           particle swarm: 15 particles in [0, 1]^27, a particle's set = its K largest coordinates,
#                 w = 0.7, c1 = c2 = 1.5
# Test (2025-26, never used by the search): the chosen set of each method gets the full E14 broadcast (out-of-fold,
# 300 trees, 3 units) and the E6 split-res box model (200 k windows, 3 seeds). Also: E14's random 10 and all 27 nodes.
# PRE-REGISTERED RULE (written before the run): a metaheuristic is worth it if GA or PSO beats greedy by <= -0.2 % RMSE
#   with a 95 % CI below 0 on seen AND unseen stations; otherwise "greedy is enough". Placement (best of the four)
#   vs E14's random 10 is reported the same way. Limitation: one search run per method (one random seed).
from nb import nb04_cells, code, md, notebook
import exp_student as es
import exp_split as sp
import exp_memory as em
import exp_nodes as en

GPU = False
DATASETS = ["samiulseikh/aqi-features"]

BROADCAST = en.NODES[:en.NODES.index("node_rows = []")]          # NODE_COUNTS, ORDER and broadcast(net) of E14

SEARCH = """
# the cheap fitness of a node set (validation year only), shared by all four searches
K, BUDGET = (3, 78) if SMOKE else (10, 225)                 # 225 = 27 + 26 + ... + 18 = what greedy needs
FAST = dict(PARAMS, learning_rate=0.1, num_leaves=15)
FIT_TREES = 10 if SMOKE else 100
TR_H, VA_H = np.flatnonzero(is_train)[::2], np.flatnonzero(SPLIT == "val")
CACHE = {}

def fitness(key):
    if key not in CACHE:
        net = np.array(key)
        r25, r10 = np.nanmean(S25[0][:, net], 1), np.nanmean(S10[0][:, net], 1)
        cols = {}
        for name, R in (("r25", r25), ("r10", r10)):
            for k in (0, 1, 2, 3, 6, 12, 23):
                cols[f"{name}_l{k}"] = lagged(R, k)
            cols[f"{name}_d1"], cols[f"{name}_d3"] = R - lagged(R, 1), R - lagged(R, 3)
        for name in ("rh", "t", "mq7_n", "wind_u", "wind_v"):
            cols[f"reg_{name}"] = np.nanmean(sensor(0, name)[:, net], 1)
        for k, name in enumerate(("e_t", "e_rh", "e_p", "e_u", "e_v", "e_rain", "e_sw")):
            cols[name] = np.nanmean(W[:, net, k], 1)
        for name in ("hod_sin", "hod_cos", "doy_sin", "doy_cos", "dow_sin", "dow_cos"):
            cols[name] = grids[0]["X"][:, 0, FEATURES.index(name)]
        tab = pd.DataFrame(cols)
        logpm = np.log1p(grids[0]["pm"][:, net])                # trained on the truth of the K nodes (as E14) ...
        skills = []
        for j, (p, h) in enumerate(OUTPUTS):
            own = np.full(T_ALL, np.nan)
            own[:-h] = np.nanmean(logpm[h:, :, p] - logpm[:-h, :, p], 1)
            ok = np.isfinite(own[TR_H])
            m = lgb.train(FAST, lgb.Dataset(tab.iloc[TR_H[ok]], own[TR_H[ok]]), FIT_TREES)
            va = VA_H[np.isfinite(TARGET[VA_H, j])]                 # ... and scored against the WHOLE city's change
            pred = m.predict(tab.iloc[va])
            skills.append(100 * (1 - np.sqrt(np.mean((pred - TARGET[va, j]) ** 2) / np.mean(TARGET[va, j] ** 2))))
        CACHE[key] = float(np.mean(skills))
    return CACHE[key]

# every method gets its own budget of DIFFERENT sets; the cache only saves time when two methods try the same set
class OutOfBudget(Exception):
    pass
trace = []
def make_eval(method):
    tried = {}
    def ev(nodes):
        key = tuple(sorted(int(x) for x in nodes))
        if key not in tried:
            if len(tried) >= BUDGET:
                raise OutOfBudget
            tried[key] = fitness(key)
            best = max(v for k, v in tried.items() if len(k) == K) if any(len(k) == K for k in tried) else np.nan
            trace.append(dict(method=method, tries=len(tried), best_so_far=best))
        return tried[key]
    return ev, tried

rng = np.random.default_rng(1)
def random_search(ev):
    while True:
        ev(rng.choice(TRAIN_ST, K, replace=False))

def greedy(ev):
    chosen = []
    while len(chosen) < K:
        chosen.append(max((c for c in TRAIN_ST if c not in chosen), key=lambda c: ev(chosen + [c])))

def genetic(ev, n=15):
    pop = [rng.choice(TRAIN_ST, K, replace=False) for _ in range(n)]
    for gen in range(500):                                          # stops on the budget (or after 500 generations)
        fit = [ev(p) for p in pop]
        order = np.argsort(fit)[::-1]
        new = [pop[order[0]], pop[order[1]]]                         # elitism
        while len(new) < n:
            a, b = [pop[max(rng.choice(n, 3, replace=False), key=lambda i: fit[i])] for _ in range(2)]   # tournaments
            child = rng.choice(np.union1d(a, b), K, replace=False)
            if rng.random() < 0.5:                                   # mutation: swap one node for an outside one
                child[rng.integers(K)] = rng.choice(np.setdiff1d(TRAIN_ST, child))
            new.append(child)
        pop = new

def swarm(ev, n=15, w=0.7, c1=1.5, c2=1.5):
    decode = lambda x: TRAIN_ST[np.argsort(x)[-K:]]                 # a particle's set = its K largest coordinates
    X = rng.random((n, len(TRAIN_ST)))
    V = np.zeros_like(X)
    P, Pf = X.copy(), np.array([ev(decode(x)) for x in X])
    for it in range(500):
        g = P[np.argmax(Pf)]
        r1, r2 = rng.random((2,) + X.shape)
        V = w * V + c1 * r1 * (P - X) + c2 * r2 * (g - X)
        X = X + V
        for i in range(n):
            f = ev(decode(X[i]))
            if f > Pf[i]:
                P[i], Pf[i] = X[i].copy(), f

CHOSEN, start = {}, time.time()
for method, search in (("random", random_search), ("greedy", greedy), ("GA", genetic), ("PSO", swarm)):
    ev, tried = make_eval(method)
    try:
        search(ev)
    except OutOfBudget:
        pass
    sets = {k: v for k, v in tried.items() if len(k) == K}
    CHOSEN[method] = max(sets, key=sets.get)
    print(method, "tries:", len(tried), "| best val fitness:", round(sets[CHOSEN[method]], 2), "| set:", CHOSEN[method],
          f"| {(time.time() - start) / 60:.0f} min", flush=True)
CHOSEN["random10-E14"] = tuple(int(x) for x in np.sort(ORDER[:K]))
CHOSEN["all27"] = tuple(int(x) for x in TRAIN_ST)
pd.DataFrame(trace).to_csv(OUT / "search_trace.csv", index=False)
print("val fitness of E14's random 10:", round(fitness(CHOSEN["random10-E14"]), 2), "| all 27:", round(fitness(CHOSEN["all27"]), 2))
"""

FINAL = """
# test: the full E14 broadcast of every chosen set, and the side inputs of the box model
quality = []
for method, key in CHOSEN.items():
    rhat, r25, r10, target = broadcast(np.array(key))
    for j in range(6):
        ok = (SPLIT == "test") & np.isfinite(TARGET[:, j]) & np.isfinite(rhat[0][:, j])
        quality.append(dict(method=method, output=j, val_fitness=fitness(key), nodes=" ".join(map(str, key)),
                            test_broadcast_skill=100 * (1 - np.sqrt(np.mean((rhat[0][ok, j] - TARGET[ok, j]) ** 2) / np.mean(TARGET[ok, j] ** 2)))))
    for s in (train, val, test, unseen):
        f, rh = np.zeros((len(s["row"]), 8), np.float32), np.zeros((len(s["row"]), 6), np.float32)
        for u in range(3):
            k = s["unit"] == u
            r, i = s["row"][k], s["station"][k]
            rh[k] = np.nan_to_num(rhat[u][r])
            f[k] = np.nan_to_num(np.column_stack([rhat[u][r] * 3, r25[u][r] - S25[u][r, i], r10[u][r] - S10[u][r, i]]))
        s[f"split_{method}"], s[f"rhat_{method}"] = f, rh
quality = pd.DataFrame(quality)
quality.to_csv(OUT / "placement_quality.csv", index=False)
print(quality.groupby("method")[["val_fitness", "test_broadcast_skill"]].mean().round(2).to_string())
"""

ARMS = """ARMS = {m: ([f"split_{m}"], True, "huber") for m in ("random10-E14", "random", "greedy", "GA", "PSO", "all27")}"""

PAIRS = """PAIRS = [("GA", "greedy"), ("PSO", "greedy"), ("random", "greedy"), ("GA", "random10-E14"), ("PSO", "random10-E14"),
         ("greedy", "random10-E14"), ("random", "random10-E14"), ("greedy", "all27"), ("GA", "all27"), ("PSO", "all27")]"""

VERDICT = """
# the pre-registered rule: GA or PSO beats greedy by <= -0.2 % RMSE, CI below 0, seen AND unseen
g = tests.set_index(["A", "B", "stations"])
wins = [m for m in ("GA", "PSO") if all(g.loc[(m, "greedy", s), "rmse_change_pct"] <= -0.2 and g.loc[(m, "greedy", s), "ci_high"] < 0
                                        for s in ("seen", "unseen"))]
print("VERDICT:", f"metaheuristic placement beats greedy: {wins}" if wins else "greedy is enough (GA / PSO do not beat it)")
pd.DataFrame([dict(rule="GA or PSO vs greedy <= -0.2 % RMSE, CI < 0, seen and unseen", winners=" ".join(wins), passed=bool(wins))]).to_csv(OUT / "verdict.csv", index=False)
"""


def swap(text, old, new):
    assert text.count(old) == 1, old[:60]
    return text.replace(old, new)


def build(smoke):
    nb4 = nb04_cells()
    setup = es.SETUP.replace("SMOKE = False", "SMOKE = True") if smoke else es.SETUP
    setup = setup.replace('Path("../data/6_experiments/student")', 'Path("../data/6_experiments/placement")')
    old_arms = sp.MODEL[sp.MODEL.index("ARMS = {"):sp.MODEL.index("def build")]
    model = swap(sp.MODEL, old_arms, ARMS + "\n\n")
    model = swap(model, '([s["rhat"]] if residual else [])', '([s["rhat_" + sides[0][len("split_"):]]] if residual else [])')
    run = sp.RUN.replace("split_results.csv", "results.csv")
    cells = [md("# Experiment 16: node placement by search (random, greedy, genetic algorithm, particle swarm)"),
             code(setup), nb4[76], nb4[79], code(es.DATA), nb4[82], code(es.SIDE), nb4[85], nb4[86], nb4[87],
             code(sp.REGION), code(sp.CLOUD), code(sp.DENOISE), code(BROADCAST), code(SEARCH), code(FINAL),
             code(model), code(run), code(PAIRS + em.SUMMARY), code(VERDICT)]
    return notebook([dict(c) for c in cells])
