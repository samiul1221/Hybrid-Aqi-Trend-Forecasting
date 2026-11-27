# V5-FINAL, stage 2 of 2 (GPU, data v2): ARCHITECTURE v5 measured end to end on the FULL training data.
#   cloud  the graph model of stage 1 (exp_v5cloud.py, out-of-fold) -> each box's PERSONAL forecast (6 bytes) + the
#          regional level R (2 bytes, for the memory and the level gaps)
#   box    GDC-CNN + ctx + node memory; residual output = the cloud's personal forecast + the box's correction from its
#          fresh 24 h window; fault-augmented training; ALL 2.59 M training windows (27 stations, 2018-23)
#   safety the box-alone model is the fallback (broadcast not from the current hour: E12; node not following the region:
#          E19), trained the same way (fault-augmented)
# Arms (3 seeds each; same test windows as every experiment; seen = 27 training stations, unseen = 5 hold-out):
#   ctx        box alone, clean training (the reference of every experiment)
#   ctx-aug    box alone, fault-augmented = the v5 FALLBACK model
#   v4         architecture v4 (LightGBM after the GNN, city-wide broadcast), fault-augmented: v4 vs v5 in the SAME run
#   v5-clean   the v5 box model, clean training (cost of fault training)
#   v5         the v5 box model, fault-augmented = THE PROPOSED BOX MODEL
# Also measured: the 3-model ensemble (mean of the 3 seeds) of every arm.
# PRE-REGISTERED (written before the run):
#   headline  v5 vs ctx <= -5 % RMSE with the 95 % CI below 0 on seen AND unseen stations
#   v5 > v4   v5 vs v4: 95 % CI below 0 on seen AND unseen stations
#   fallback  ctx-aug within +0.5 % of ctx on seen and unseen
# Saves all forecasts (v5_preds.npz: val / seen / unseen, mean over seeds, + both broadcasts) for the laptop analyses
# (e15b_box.py, e19_fallback.py), and the seed-0 v5, v4 and ctx-aug models as Keras + TFLite + C header.
from nb import nb04_cells, code, md, notebook
import exp_student as es
import exp_split as sp
import exp_memory as em
import exp_faults as ef
import exp_final2 as f2
import exp_personal as ep
import exp_v4final as v4

GPU = True
DATASETS = ["samiulseikh/aqi-features"]
KERNELS = ["samiulseikh/aqi-exp-v5cloud"]

AUG_ALL = """
# fault-augmented copy of ALL training windows (E13 recipe: 4 kinds on separate random 48 h episodes)
is_tr = SPLIT == "train"
aug_X = {}
for u in range(3):
    X = CLEAN_X[u]
    for k, kind in enumerate(("stuck", "drift", "spike", "dead")):
        act, st0 = episodes(48, is_tr, seed=100 + 10 * u + k, gap=4 * 14 * 24)
        X = corrupt(X, kind, act, st0, seed=k)
    aug_X[u] = X
set_network(aug_X)
train_aug = make_big(big_w, full_set)
train_aug["split_stack"], train_aug["rhat_stack"] = stack_features(train_aug)     # for the v4 arm
train_aug["pers"], train_aug["rhat_pers"] = personal_features(train_aug)          # for the v5 arms
set_network(CLEAN_X)
del aug_X
gc.collect()
print("augmented training set:", train_aug["x"].shape, flush=True)
"""

ARMS = """ARMS = {"ctx": ([], None, "huber"), "ctx-aug": ([], None, "huber"),
        "v4": (["split_stack", "mem"], "rhat_stack", "huber"),
        "v5-clean": (["pers", "mem"], "rhat_pers", "huber"), "v5": (["pers", "mem"], "rhat_pers", "huber")}
AUG_ARMS, EXPORT_ARMS = {"ctx-aug", "v4", "v5"}, {"ctx-aug", "v4", "v5"}"""

PAIRS = """PAIRS = [("v5", "ctx"), ("v5", "v4"), ("v5", "v5-clean"), ("v5", "ctx-aug"), ("v4", "ctx"), ("ctx-aug", "ctx")]"""

VERDICT = """
# the pre-registered checks
g = tests.set_index(["A", "B", "stations"])
both = ("seen", "unseen")
checks = [dict(check="headline: v5 vs ctx <= -5 %, CI < 0, seen and unseen",
               passed=bool(all(g.loc[("v5", "ctx", s), "rmse_change_pct"] <= -5 and g.loc[("v5", "ctx", s), "ci_high"] < 0 for s in both))),
          dict(check="v5 beats v4: CI < 0, seen and unseen",
               passed=bool(all(g.loc[("v5", "v4", s), "ci_high"] < 0 for s in both))),
          dict(check="fallback: ctx-aug within +0.5 % of ctx, seen and unseen",
               passed=bool(all(g.loc[("ctx-aug", "ctx", s), "rmse_change_pct"] <= 0.5 for s in both)))]
print(pd.DataFrame(checks).to_string())
pd.DataFrame(checks).to_csv(OUT / "verdict.csv", index=False)

# the 3-model ensemble (mean of the 3 seeds) of every arm vs one model
def skill(p, s):
    return 100 * (1 - np.sqrt(((p - s["y"]) ** 2).mean() / (s["y"] ** 2).mean()))
res = pd.DataFrame(rows)
ens = []
for arm in ARMS:
    for name, s in (("seen", test), ("unseen", unseen)):
        ps = [preds[k] for k in preds if k[0] == arm and k[2] == name]
        if ps:
            ens.append(dict(arm=arm, stations=name, one_model=res[(res.arm == arm) & (res.stations == name)].skill.mean(),
                            ensemble_of_3=skill(np.mean(ps, axis=0), s)))
ens = pd.DataFrame(ens)
ens.to_csv(OUT / "ensemble.csv", index=False)
print(ens.round(2).to_string())

# all forecasts (mean over seeds) + both broadcasts, for the laptop analyses
save = {}
for name, s in (("val", val), ("seen", test), ("unseen", unseen)):
    save[f"{name}_y"], save[f"{name}_row"], save[f"{name}_station"], save[f"{name}_unit"] = s["y"], s["row"], s["station"], s["unit"]
    save[f"{name}_base"], save[f"{name}_rhat_pers"], save[f"{name}_rhat_stack"] = s["base"], s["rhat_pers"], s["rhat_stack"]
    for arm in ARMS:
        ps = [preds[k] for k in preds if k[0] == arm and k[2] == name]
        if ps:
            save[f"{name}_{arm}"] = np.mean(ps, axis=0).astype(np.float32)
np.savez_compressed(OUT / "v5_preds.npz", **save)
print("saved forecasts:", len(save), "arrays; total minutes:", round((time.time() - NOTEBOOK_START) / 60))
"""


def swap(text, old, new):
    assert text.count(old) == 1, old[:60]
    return text.replace(old, new)


def build(smoke):
    nb4 = nb04_cells()
    setup = es.SETUP.replace("SMOKE = False", "SMOKE = True") if smoke else es.SETUP
    setup = setup.replace('Path("../data/6_experiments/student")', 'Path("../data/6_experiments/v5final")')
    old_arms = sp.MODEL[sp.MODEL.index("ARMS = {"):sp.MODEL.index("def build")]
    model = swap(sp.MODEL, old_arms, ARMS + "\n\n")
    model = swap(model, '([s["rhat"]] if residual else [])', '([s[residual]] if residual else [])')   # residual = which forecast
    metrics = sp.RUN[:sp.RUN.index("rows, preds = [], {}")]
    cells = [md("# V5-FINAL: architecture v5 end to end (cloud graph model -> personal forecast per box -> box model with memory)"),
             code(setup), nb4[76], nb4[79], code(es.DATA), nb4[82], code(es.SIDE), code(v4.ALL_WINDOWS),
             nb4[85], nb4[86], nb4[87], code(sp.REGION), code(sp.CLOUD), code(sp.DENOISE), code(em.MEMORY),
             code(f2.STACK), code(ep.PERSONAL), code(ef.FAULTS), code(AUG_ALL), code(model), code(metrics + v4.RUN),
             code(PAIRS + em.SUMMARY), code(VERDICT)]
    return notebook([dict(c) for c in cells])
