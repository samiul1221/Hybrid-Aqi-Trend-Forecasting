# Experiment 18 (CPU, data v2): VERTICAL DILUTION. Does the mixing (boundary-layer) height help the regional forecast?
# Fluid-physics reason (urban box model, well-mixed layer of height H over a city of size L):
#     dC/dt = S / H  -  (U / L)(C - C_background)  -  (1 / H)(dH/dt)(C - C_above)        [last term only when H grows]
# PM is diluted when the mixing layer grows (morning) and trapped when it collapses (evening, winter nights).
# Ventilation coefficient VC = H * U (how well the city air is flushed). No input of the project has H so far.
# H = ERA5 boundary-layer height (Open-Meteo, experiments/build_blh.py), value at the midpoint of the IST hour t.
# (Open-Meteo has no ERA5 H for Jan-Jun 2024: filled with the usual month-hour value; train and test are complete.)
# Only the CLOUD changes: the regional LightGBM (stacked on the graph model, the E11b winner) gets extra inputs:
#   stack            E11b broadcast (reference)
#   stack+prior      + the USUAL change of ln H from t to t+1..3 (per month and IST hour, learned on 2018-23 only):
#                      the box-model dilution term with no day-specific information (does the daily shape alone help?)
#   stack+H+prior    + ln H(t), its 1 h / 3 h change, ln VC(t), ln H(t) minus its usual value, + the prior   (E18)
#   placebo          as stack+H+prior, but H of one week EARLIER (same numbers, wrong day)
#   ctx              box alone
# Fair: only H at hour t and its usual daily course; ERA5's ACTUAL future H would be an oracle (not used).
# Box model = E6 split-res (200 k windows, 3 seeds), it differs only in the broadcast it receives.
# PRE-REGISTERED RULE (written before the run): E18 passes if stack+H+prior beats stack by <= -0.3 % RMSE with the 95 %
#   CI below 0 on seen AND unseen stations, AND beats the placebo with the CI below 0 on both.
# Check: the stack arm should be close to E11b's stack (18.45 / 20.67, data v1).
from nb import nb04_cells, code, md, notebook
import exp_student as es
import exp_split as sp
import exp_memory as em

GPU = False
DATASETS = ["samiulseikh/aqi-features", "samiulseikh/aqi-blh"]
KERNELS = ["samiulseikh/aqi-exp-gnnreg"]

SOURCES = """
# inputs: the graph model's regional forecast (data v2) and the mixing height H
gnn_file = next(Path("/kaggle/input").rglob("gnn_regional.npz")) if ON_KAGGLE else Path("../data/6_experiments/gnnreg_v2/gnn_regional.npz")
blh_file = next(Path("/kaggle/input").rglob("blh.npz")) if ON_KAGGLE else FEAT / "blh.npz"
gz, bz = np.load(gnn_file), np.load(blh_file)
assert (gz["ts"] == g0["ts"]).all() and (bz["ts"] == g0["ts"]).all(), "inputs are not aligned with the grids"
GREG = {u: gz[f"G{u}"].astype(np.float32) for u in range(3)}
lnH = np.log(np.clip(np.nanmean(bz["H"][:, TRAIN_ST], 1), 10, None))            # regional ln mixing height (m)
U = np.hypot(np.nanmean(W[:, TRAIN_ST, 3], 1), np.nanmean(W[:, TRAIN_ST, 4], 1))  # regional ERA5 wind speed (m/s)
print("H filled:", round(float(np.isfinite(lnH).mean()), 3), "| median H (m):", round(float(np.exp(np.nanmedian(lnH)))))

# the usual daily course of ln H per (month, IST hour), from the TRAINING years only
MONTH_ALL = pd.to_datetime(g0["ts"], unit="s", utc=True).tz_convert("Asia/Kolkata").month.to_numpy()
HOUR_ALL = g0["ist_hour"]
CLIM = pd.Series(lnH[is_train]).groupby([MONTH_ALL[is_train], HOUR_ALL[is_train]]).mean()
def usual(hour):
    return CLIM.reindex(pd.MultiIndex.from_arrays([MONTH_ALL, hour % 24])).to_numpy()
C0 = usual(HOUR_ALL)
# Open-Meteo has no ERA5 boundary-layer height for Jan-Jun 2024 (validation year only; train and test are complete):
# those hours get the usual value. This only affects the box model's early stopping, and if anything it HURTS the
# H arms (flat H in half of the validation year), so a pass stays trustworthy.
print("hours with no H (filled with the usual value):", int(np.isnan(lnH).sum()), "| in test:", int(np.isnan(lnH[SPLIT == "test"]).sum()))
lnH = np.where(np.isfinite(lnH), lnH, C0)
PRIOR = {f"prior_{h}": usual(HOUR_ALL + h) - C0 for h in (1, 2, 3)}          # usual ln H change from t to t+h

def h_columns(lnh):
    return {"lnH": lnh, "lnH_d1": lnh - lagged(lnh, 1), "lnH_d3": lnh - lagged(lnh, 3),
            "lnVC": lnh + np.log(np.clip(U, 0.1, None)), "lnH_anomaly": lnh - C0}
EXTRA = {"stack": {}, "stack+prior": PRIOR, "stack+H+prior": {**h_columns(lnH), **PRIOR},
         "placebo": {**h_columns(np.roll(lnH, 168)), **PRIOR}}

# one LightGBM per source: regional table + the 6 graph forecasts + the extra columns, out-of-fold as the CLOUD cell
def fit_source(extra):
    tabs = {u: pd.concat([TAB[u], pd.DataFrame(GREG[u], columns=[f"g{j}" for j in range(6)]), pd.DataFrame(extra)], axis=1) for u in range(3)}
    out = {u: np.full((T_ALL, len(OUTPUTS)), np.nan, np.float32) for u in range(3)}
    for j in range(len(OUTPUTS)):
        def fit(hours):
            x = pd.concat([tabs[u].iloc[hours] for u in range(3)])
            y = np.concatenate([TARGET[hours, j]] * 3)
            ok = np.isfinite(y)
            return lgb.train(PARAMS, lgb.Dataset(x[ok], y[ok]), 300 if not SMOKE else 10)
        for fold in FOLDS:
            held = is_train & np.isin(YEAR, fold)
            m = fit(np.flatnonzero(is_train & ~held))
            for u in range(3):
                out[u][held, j] = m.predict(tabs[u][held])
        m = fit(np.flatnonzero(is_train))
        for u in range(3):
            out[u][~is_train, j] = m.predict(tabs[u][~is_train])
    return out
RV = {name: fit_source(extra) for name, extra in EXTRA.items()}

# how well each source forecasts the true city-wide change on the test hours (unit 0, skill vs "no change")
quality = []
for name, src in RV.items():
    for j in range(len(OUTPUTS)):
        ok = (SPLIT == "test") & np.isfinite(TARGET[:, j]) & np.isfinite(src[0][:, j])
        quality.append(dict(source=name, output=j, skill=100 * (1 - np.sqrt(np.mean((src[0][ok, j] - TARGET[ok, j]) ** 2) / np.mean(TARGET[ok, j] ** 2)))))
quality = pd.DataFrame(quality)
quality.to_csv(OUT / "regional_quality.csv", index=False)
print(quality.groupby("source").skill.mean().round(2).to_string())

# the box model's side inputs per source: [6 forecasts x3, R25 - own25, R10 - own10] and the raw 6 forecasts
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

ARMS = """ARMS = {"ctx": ([], False, "huber"), "stack": (["split_stack"], True, "huber"),
        "stack+prior": (["split_stack+prior"], True, "huber"), "stack+H+prior": (["split_stack+H+prior"], True, "huber"),
        "placebo": (["split_placebo"], True, "huber")}"""

PAIRS = """PAIRS = [("stack+H+prior", "stack"), ("stack+H+prior", "placebo"), ("stack+prior", "stack"), ("placebo", "stack"),
         ("stack", "ctx"), ("stack+H+prior", "ctx")]"""

VERDICT = """
# the pre-registered rule, and the check against E11b
g = tests.set_index(["A", "B", "stations"])
def below(a, b):
    return all((a, b, s) in g.index and g.loc[(a, b, s), "ci_high"] < 0 for s in ("seen", "unseen"))
gain = all((("stack+H+prior", "stack", s) in g.index) and g.loc[("stack+H+prior", "stack", s), "rmse_change_pct"] <= -0.3 for s in ("seen", "unseen"))
passed = bool(gain and below("stack+H+prior", "stack") and below("stack+H+prior", "placebo"))
mean = pd.DataFrame(rows).groupby(["arm", "stations"]).skill.mean()
print("VERDICT:", "E18 passes (mixing height helps, and beats its placebo)" if passed else "E18 fails")
print("check vs E11b stack (18.45 / 20.67, data v1):", round(float(mean[("stack", "seen")]), 2), "/", round(float(mean[("stack", "unseen")]), 2))
pd.DataFrame([dict(rule="stack+H+prior vs stack <= -0.3 %, CI < 0, and vs placebo CI < 0, seen and unseen", passed=passed,
                   stack_seen=mean[("stack", "seen")], stack_unseen=mean[("stack", "unseen")])]).to_csv(OUT / "verdict.csv", index=False)
"""


def swap(text, old, new):
    assert text.count(old) == 1, old[:60]
    return text.replace(old, new)


def build(smoke):
    nb4 = nb04_cells()
    setup = es.SETUP.replace("SMOKE = False", "SMOKE = True") if smoke else es.SETUP
    setup = setup.replace('Path("../data/6_experiments/student")', 'Path("../data/6_experiments/blh")')
    old_arms = sp.MODEL[sp.MODEL.index("ARMS = {"):sp.MODEL.index("def build")]
    model = swap(sp.MODEL, old_arms, ARMS + "\n\n")
    model = swap(model, '([s["rhat"]] if residual else [])', '([s["rhat_" + sides[0][len("split_"):]]] if residual else [])')
    run = sp.RUN.replace("split_results.csv", "results.csv")
    run = swap(run, '    rows.append(dict(arm="cloud-regional-only", seed=0, stations=name, **metrics(s["rhat"], s)))',
               '    for v in RV:\n        rows.append(dict(arm="regional-only-" + v, seed=0, stations=name, **metrics(s["rhat_" + v], s)))')
    cells = [md("# Experiment 18: vertical dilution (boundary-layer height) in the regional broadcast"),
             code(setup), nb4[76], nb4[79], code(es.DATA), nb4[82], code(es.SIDE), nb4[85], nb4[86], nb4[87],
             code(sp.REGION), code(sp.CLOUD), code(sp.DENOISE), code(SOURCES), code(model), code(run),
             code(PAIRS + em.SUMMARY), code(VERDICT)]
    return notebook([dict(c) for c in cells])
