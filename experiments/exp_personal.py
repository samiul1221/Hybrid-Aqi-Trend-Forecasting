# Idea 20, step 2 (CPU, data v2): the box gets the cloud's PERSONAL forecast (its own station's GNN forecast, 6 bytes)
# instead of / besides the city-wide broadcast, and predicts only the correction:
#     forecast = cloud's personal forecast + box correction (fresh 24 h window, node memory)
# The cloud is always behind (it forecasts from the last upload); the box sees its own sensors now (e.g. a fire next
# to it), so the box should still add a correction on top. Personal forecasts: exp_pcloud.py (out-of-fold in the
# training years; the 5 hold-out boxes get theirs from the graph of all 32 stations, their true PM never an input).
# Arms (E6 box model, 200 k windows, 3 seeds; memory kept, no consensus, as in architecture v4):
#   ctx                box alone
#   regional           v4 today: city broadcast (LightGBM after the GNN) + memory, residual on the city forecast
#   personal-only      the cloud's personal forecast used directly (no box model: reference row)
#   personal           personal forecast + level gaps + memory, residual on the personal forecast
#   personal+regional  both broadcasts + memory, residual on the personal forecast
#   personal-placebo   the personal forecast of ANOTHER station (same numbers, wrong node), residual on it
# PRE-REGISTERED RULE (written before the run): the personal broadcast is kept if `personal` beats `regional` by
#   <= -0.3 % RMSE with the 95 % CI below 0 on seen AND unseen stations, AND beats `personal-placebo` with the CI below 0.
#   Also reported: personal vs personal-only = what the box adds on top of the cloud's personal forecast.
from nb import nb04_cells, code, md, notebook
import exp_student as es
import exp_split as sp
import exp_memory as em
import exp_final2 as f2

GPU = False
DATASETS = ["samiulseikh/aqi-features"]
KERNELS = ["samiulseikh/aqi-exp-pcloud"]

PERSONAL = """
# the cloud's personal forecast of every window's own station (and of another station: the placebo)
pfile = next(Path("/kaggle/input").rglob("gnn_personal.npz")) if ON_KAGGLE else Path("../data/6_experiments/pcloud/gnn_personal.npz")
pz = np.load(pfile)
assert (pz["ts"] == g0["ts"]).all(), "personal forecasts are not aligned with the grids"
PERS = {u: pz[f"P{u}"] for u in range(3)}
print("personal forecasts filled (unit 0, test): training stations", round(float(np.isfinite(PERS[0][SPLIT == "test"][:, TRAIN_ST, 0]).mean()), 3),
      "| hold-out", round(float(np.isfinite(PERS[0][SPLIT == "test"][:, np.flatnonzero(g0["holdout"]), 0]).mean()), 3))

# placebo partner: always ANOTHER training station (hold-out stations have no personal forecast in the training years)
PSWAP = np.array([TRAIN_ST[(int(np.searchsorted(TRAIN_ST, i)) + 7) % len(TRAIN_ST)] for i in range(NS)])

def personal_features(s, swap=False):
    f, rh = np.zeros((len(s["row"]), 8), np.float32), np.zeros((len(s["row"]), 6), np.float32)
    for u in range(3):
        k = s["unit"] == u
        r, i = s["row"][k], s["station"][k]
        j = PSWAP[i] if swap else i                      # placebo: another node's personal forecast
        p = np.nan_to_num(PERS[u][r, j])
        rh[k] = p
        f[k] = np.nan_to_num(np.column_stack([p * 3, R25[u][r] - S25[u][r, i], R10[u][r] - S10[u][r, i]]))
    return f, rh

for s in (train, val, test, unseen):
    s["pers"], s["rhat_pers"] = personal_features(s)
    s["persX"], s["rhat_persX"] = personal_features(s, swap=True)
"""

ARMS = """ARMS = {"ctx": ([], None, "huber"), "regional": (["split_stack", "mem"], "rhat_stack", "huber"),
        "personal": (["pers", "mem"], "rhat_pers", "huber"), "personal+regional": (["pers", "split_stack", "mem"], "rhat_pers", "huber"),
        "personal-placebo": (["persX", "mem"], "rhat_persX", "huber")}"""

REFERENCE = """
# reference: the cloud's personal forecast used directly (no box model), scored like the arms (same for every seed)
for seed in SEEDS:
    for name, s in (("seen", test), ("unseen", unseen)):
        preds[("personal-only", seed, name)] = s["rhat_pers"]
for name, s in (("seen", test), ("unseen", unseen)):
    rows.append(dict(arm="personal-only", seed=0, stations=name, **metrics(s["rhat_pers"], s)))
pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)
"""

PAIRS = """PAIRS = [("personal", "regional"), ("personal", "personal-placebo"), ("personal", "personal-only"),
         ("personal+regional", "personal"), ("regional", "ctx"), ("personal", "ctx"), ("personal-only", "regional")]"""

VERDICT = """
# the pre-registered rule
g = tests.set_index(["A", "B", "stations"])
def below(a, b, limit=None):
    return all((a, b, s) in g.index and g.loc[(a, b, s), "ci_high"] < 0 and (limit is None or g.loc[(a, b, s), "rmse_change_pct"] <= limit)
               for s in ("seen", "unseen"))
kept = bool(below("personal", "regional", -0.3) and below("personal", "personal-placebo"))
box_adds = {s: g.loc[("personal", "personal-only", s), "rmse_change_pct"] for s in ("seen", "unseen")}
print("VERDICT:", "personal broadcast KEPT" if kept else "personal broadcast fails", "| what the box adds on top of the personal forecast:", box_adds)
pd.DataFrame([dict(rule="personal vs regional <= -0.3 % and vs placebo, CI < 0, seen and unseen", passed=kept,
                   box_adds_seen=box_adds["seen"], box_adds_unseen=box_adds["unseen"])]).to_csv(OUT / "verdict.csv", index=False)
"""


def swap(text, old, new):
    assert text.count(old) == 1, old[:60]
    return text.replace(old, new)


def build(smoke):
    nb4 = nb04_cells()
    setup = es.SETUP.replace("SMOKE = False", "SMOKE = True") if smoke else es.SETUP
    setup = setup.replace('Path("../data/6_experiments/student")', 'Path("../data/6_experiments/personal")')
    old_arms = sp.MODEL[sp.MODEL.index("ARMS = {"):sp.MODEL.index("def build")]
    model = swap(sp.MODEL, old_arms, ARMS + "\n\n")
    model = swap(model, '([s["rhat"]] if residual else [])', '([s[residual]] if residual else [])')   # residual = which forecast
    run = sp.RUN.replace("split_results.csv", "results.csv")
    cells = [md("# Idea 20: the cloud's personal forecast per box, corrected by the box"),
             code(setup), nb4[76], nb4[79], code(es.DATA), nb4[82], code(es.SIDE), nb4[85], nb4[86], nb4[87],
             code(sp.REGION), code(sp.CLOUD), code(sp.DENOISE), code(em.MEMORY), code(f2.STACK), code(PERSONAL),
             code(model), code(run), code(REFERENCE), code(PAIRS + em.SUMMARY), code(VERDICT)]
    return notebook([dict(c) for c in cells])
