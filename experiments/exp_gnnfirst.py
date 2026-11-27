# Experiment 11b (CPU): where should the regional forecast come from? LightGBM BESIDE the graph model (current design, E6)
# or built FROM the graph model (the user's question: "why not LightGBM after the GNN?").
# All arms are the E6 split-res box model (GDC-CNN + ctx + broadcast, residual output, Huber loss, 200k windows, 3 seeds).
# They differ ONLY in the 6 regional-forecast numbers of the broadcast (the level gaps R - own are identical in every arm):
#   ctx          box alone, no broadcast (reference, E6 scored 16.01 seen / 17.48 unseen)
#   lgb          LightGBM on regional means of the boxes' own sensors + ERA5 now (E6 split-res: 17.73 / 19.92)   <- current
#   gnn          mean over the 27 stations of the graph model's (T1) own +1..+3 h forecasts (from exp_gnnreg, out-of-fold)
#   stack        LightGBM on the same features + the 6 graph-model regional forecasts ("LightGBM after the GNN")
#   gnn-shifted  placebo: the graph forecast of one week EARLIER (time-misaligned, so it cannot know the current hour)
#   gnn-oracle   like gnn but the graph model reads ERA5 ACTUAL future weather (upper bound only, NOT in the rule:
#                live forecasts do not have it). "gnn" and "stack" use the fair graph model (weather of hour t only),
#                fixed 22 Nov before the full run, so all decision arms see the same information as LightGBM.
# Extra reference rows: each source used directly as every box's forecast ("regional-only-*").
# PRE-REGISTERED RULE (written before the run, not changed afterwards):
#   GNN-first wins     if gnn or stack beats lgb by <= -0.3 % RMSE with a 95 % CI excluding 0 on seen AND unseen stations
#   parallel is kept   if the CI of gnn vs lgb and stack vs lgb contains 0 (a tie: keep the cheaper, GNN-independent one)
#   parallel is better if a CI of gnn / stack vs lgb is entirely above 0
# LEGITIMACY CHECKS built in: (1) the ctx and lgb arms must reproduce E6 (printed in repro_check.csv); (2) the placebo must
#   lose most of the gnn gain; (3) the graph forecasts are out-of-fold (asserted in exp_gnnreg); (4) raw regional forecasts
#   of every source are saved (regional_sources.npz) so the numbers can be recomputed outside the notebook.
from nb import nb04_cells, code, md, notebook
import exp_student as es
import exp_split as sp
import exp_memory as em

GPU = False
DATASETS = ["samiulseikh/aqi-features"]
KERNELS = ["samiulseikh/aqi-exp-gnnreg"]

GNNREG = """
# the graph model's regional forecast of every hour (out-of-fold; made by the notebook aqi-exp-gnnreg) + the stack source
gnn_file = next(Path("/kaggle/input").rglob("gnn_regional.npz")) if ON_KAGGLE else Path("../data/6_experiments/gnnreg/gnn_regional.npz")
gz = np.load(gnn_file)
assert (gz["ts"] == g0["ts"]).all() and (gz["split"] == g0["split"]).all(), "graph forecasts are not aligned with the grids"
GREG = {u: gz[f"G{u}"].astype(np.float32) for u in range(3)}                  # fair graph model (no future weather)
ORAC = {u: gz[f"O{u}"].astype(np.float32) for u in range(3)}                  # oracle graph model (upper bound only)
print("graph forecasts filled:", [round(float(np.isfinite(GREG[u][:, 0]).mean()), 3) for u in range(3)])

# "LightGBM after the GNN": the same features as the cloud's regional model plus the 6 graph forecasts, same out-of-fold years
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

# the five broadcast sources (RHAT is the LightGBM one from the cell above)
RV = {"lgb": RHAT, "gnn": GREG, "stack": STK, "gnn-shifted": {u: np.roll(GREG[u], 168, axis=0) for u in range(3)},
      "gnn-oracle": ORAC}

# how well does each source forecast the true city-wide change on the test hours? (unit 0, skill against "no change")
quality = []
for name, src in RV.items():
    for j in range(len(OUTPUTS)):
        ok = (SPLIT == "test") & np.isfinite(TARGET[:, j]) & np.isfinite(src[0][:, j])
        quality.append(dict(source=name, output=j, n=int(ok.sum()),
                            skill=100 * (1 - np.sqrt(np.mean((src[0][ok, j] - TARGET[ok, j]) ** 2) / np.mean(TARGET[ok, j] ** 2)))))
quality = pd.DataFrame(quality)
quality.to_csv(OUT / "regional_quality.csv", index=False)
print(quality.pivot(index="source", columns="output", values="skill").assign(mean=lambda d: d.mean(1)).round(2).to_string())
np.savez_compressed(OUT / "regional_sources.npz", target=TARGET.astype(np.float32), split=SPLIT, ts=g0["ts"],
                    **{f"{k}_u0": v[0].astype(np.float32) for k, v in RV.items()})

# the side inputs of every window, per source: [6 forecasts x3, R25 - own25, R10 - own10] and the raw 6 forecasts
def variant_features(s, name):
    split, rhat = np.zeros((len(s["row"]), 8), np.float32), np.zeros((len(s["row"]), 6), np.float32)
    for u in range(3):
        k = s["unit"] == u
        r, i = s["row"][k], s["station"][k]
        rhat[k] = np.nan_to_num(RV[name][u][r])
        split[k] = np.nan_to_num(np.column_stack([RV[name][u][r] * 3, R25[u][r] - S25[u][r, i], R10[u][r] - S10[u][r, i]]))
    return split, rhat

for s in (train, val, test, unseen):
    for name in RV:
        s["split_" + name], s["rhat_" + name] = variant_features(s, name)
"""

ARMS = """ARMS = {"ctx": ([], False, "huber"), "lgb": (["split_lgb"], True, "huber"), "gnn": (["split_gnn"], True, "huber"),
        "stack": (["split_stack"], True, "huber"), "gnn-shifted": (["split_gnn-shifted"], True, "huber"),
        "gnn-oracle": (["split_gnn-oracle"], True, "huber")}"""

PAIRS = """PAIRS = [("lgb", "ctx"), ("gnn", "ctx"), ("stack", "ctx"), ("gnn", "lgb"), ("stack", "lgb"), ("gnn-shifted", "ctx"),
         ("gnn", "gnn-shifted"), ("lgb", "gnn-shifted"),
         ("gnn-oracle", "lgb"), ("gnn-oracle", "gnn")]"""

REPRO = """
# legitimacy check: do the ctx and lgb arms reproduce experiment 6 (same code, same data)? E6: ctx 16.01 / 17.48, split-res 17.73 / 19.92
res = pd.DataFrame(rows)
mean = res[res.arm.isin(["ctx", "lgb"])].groupby(["arm", "stations"]).skill.mean()
ref = {("ctx", "seen"): 16.01, ("ctx", "unseen"): 17.48, ("lgb", "seen"): 17.73, ("lgb", "unseen"): 19.92}
rep = pd.DataFrame([dict(arm=a, stations=s, this_run=round(float(mean[(a, s)]), 2), experiment6=v,
                         within_0p5=bool(abs(mean[(a, s)] - v) < 0.5)) for (a, s), v in ref.items() if (a, s) in mean.index])
rep.to_csv(OUT / "repro_check.csv", index=False)
print(rep.to_string())
"""


def swap(text, old, new, n=1):
    assert text.count(old) == n, old[:60]
    return text.replace(old, new)


def build(smoke):
    nb4 = nb04_cells()
    setup = es.SETUP.replace("SMOKE = False", "SMOKE = True") if smoke else es.SETUP
    setup = setup.replace('Path("../data/6_experiments/student")', 'Path("../data/6_experiments/gnnfirst")')
    old_arms = sp.MODEL[sp.MODEL.index("ARMS = {"):sp.MODEL.index("def build")]
    model = swap(sp.MODEL, old_arms, ARMS + "\n\n")
    model = swap(model, '([s["rhat"]] if residual else [])', '([s["rhat_" + sides[0][len("split_"):]]] if residual else [])')
    run = sp.RUN.replace("split_results.csv", "results.csv")
    run = swap(run, '    rows.append(dict(arm="cloud-regional-only", seed=0, stations=name, **metrics(s["rhat"], s)))',
               '    for v in RV:\n        rows.append(dict(arm="regional-only-" + v, seed=0, stations=name, **metrics(s["rhat_" + v], s)))')
    cells = [md("# Experiment 11b: should the regional forecast come from LightGBM (beside the graph model) or from the graph model?"),
             code(setup), nb4[76], nb4[79], code(es.DATA), nb4[82], code(es.SIDE), nb4[85], nb4[86], nb4[87],
             code(sp.REGION), code(sp.CLOUD), code(sp.DENOISE), code(GNNREG), code(model), code(run),
             code(PAIRS + em.SUMMARY), code(REPRO)]
    return notebook([dict(c) for c in cells])
