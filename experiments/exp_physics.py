# Experiment 20 (CPU, data v2): a small PHYSICS ENGINE on the box, from its OWN fixed sensors only
# (HDC1080 temperature + humidity, the 2 fans, BH1750 light; no new hardware, no gas concentrations).
# Two physics domains we have not tried yet (E1 / v1 tested transport physics, E18 the mixing height in the cloud):
#  1. Atmospheric thermodynamics: Delhi's winter PM2.5 is largely secondary ammonium nitrate / chloride, whose
#     gas <-> particle split depends strongly on temperature and humidity (cold, humid nights -> more particles).
#       ln Kp(T) = 118.87 - 24084 / T - 6.025 ln T        (NH4NO3 dissociation constant, ppb^2; T in K)  TODO_VERIFY
#       ln DRH = 723.7 / T + 1.6954   (DRH in %)        (NH4NO3 deliquescence relative humidity)        TODO_VERIFY
#     features: ln Kp(T_t), RH_t - DRH(T_t), and ln Kp(T_t + usual dT to t+h) - ln Kp(T_t) for h = 1, 2, 3
#     (usual dT = the usual (month, IST hour) course of the box temperature, training years: a 288-number table)
#  2. Surface energy balance / stability: night radiative cooling builds an inversion that traps PM.
#     Pasquill-Gifford class (1 = A very unstable ... 6 = F stable) from fan wind speed and BH1750 light by day,
#     wind speed only at night (the box has no cloud sensor); the cooling rate T_t - T_t-1, T_t - T_t-3;
#     the temperature range of the last 24 h. Light is capped at 65535 lux (the BH1750's real maximum).
# Not circular: the simulator only adds sensor ERRORS; how temperature / humidity relate to PM comes from real ERA5
# weather and real CPCB PM.
# Arms (E6 box model, 200 k windows, 3 seeds; "net" = the final design: stacked GNN broadcast + node memory, no consensus):
#   ctx, ctx+phys, ctx+phys-placebo        the box-alone model (also the fallback of the two safety switches)
#   net, net+phys, net+phys-placebo        the network model
#   placebo = the same 9 features from the box's own sensors one WEEK earlier (same numbers, wrong day)
# PRE-REGISTERED RULE (written before the run), separately for the box-alone and the network model:
#   physics helps if "+phys" beats the model without it by <= -0.3 % RMSE with the 95 % CI below 0 on seen AND unseen
#   stations, AND beats "+phys-placebo" with the CI below 0 on both.
from nb import nb04_cells, code, md, notebook
import exp_student as es
import exp_split as sp
import exp_memory as em
import exp_final2 as f2

GPU = False
DATASETS = ["samiulseikh/aqi-features"]
KERNELS = ["samiulseikh/aqi-exp-gnnreg"]

PHYS = """
# the box's physics features [hour, station, 9] per unit, from its own sensors, past and current hour only
def ln_kp(tc):                                   # NH4NO3 dissociation constant (ppb^2), T in deg C -> K   TODO_VERIFY
    T = tc + 273.15
    return 118.87 - 24084 / T - 6.025 * np.log(T)
def drh(tc):                                     # NH4NO3 deliquescence relative humidity (%)              TODO_VERIFY
    return np.exp(723.7 / (tc + 273.15) + 1.6954)                 # already in % (62 % at 25 C)
DAY_CLASS = np.array([[1, 1.5, 2], [1.5, 2, 3], [2, 2.5, 3], [3, 3.5, 4], [3, 4, 4]])   # rows: wind < 2, 2-3, 3-5, 5-6, > 6 m/s
def pasquill(ws, lux):                           # columns: strong / moderate / slight sunshine (lux thresholds TODO_VERIFY)
    row = np.digitize(np.nan_to_num(ws), [2, 3, 5, 6])
    col = np.where(lux >= 60000, 0, np.where(lux >= 30000, 1, 2))
    night = np.where(ws < 2, 6.0, np.where(ws < 3, 5.0, 4.0))    # no cloud sensor: wind only (F / E / D)
    return np.where(lux > 1000, DAY_CLASS[row, col], night)
def back(a, k):                                  # the value k hours earlier (NaN before the start)
    out = np.full_like(a, np.nan)
    out[k:] = a[:-k]
    return out

MONTH_ALL = pd.to_datetime(g0["ts"], unit="s", utc=True).tz_convert("Asia/Kolkata").month.to_numpy()
HOUR_ALL = g0["ist_hour"]
PHYS, PHYSX = {}, {}
for u in range(3):
    X = grids[u]["X"]
    t, rh = X[:, :, FEATURES.index("t")], X[:, :, FEATURES.index("rh")]
    ws = np.hypot(X[:, :, FEATURES.index("wind_u")], X[:, :, FEATURES.index("wind_v")])
    lux = np.minimum(np.expm1(X[:, :, FEATURES.index("ln_lux")]), 65535)
    reg_t = np.nanmean(t[:, TRAIN_ST], 1)                         # usual temperature course: training years only
    clim = pd.Series(reg_t[is_train]).groupby([MONTH_ALL[is_train], HOUR_ALL[is_train]]).mean()
    usual = lambda hour: clim.reindex(pd.MultiIndex.from_arrays([MONTH_ALL, hour % 24])).to_numpy()
    c0 = usual(HOUR_ALL)
    k0 = ln_kp(t)
    feats = [k0, rh - drh(t)]
    feats += [ln_kp(t + (usual(HOUR_ALL + h) - c0)[:, None]) - k0 for h in (1, 2, 3)]
    feats += [pasquill(ws, lux), t - back(t, 1), t - back(t, 3)]
    tt = pd.DataFrame(t)
    feats += [(tt.rolling(24, min_periods=12).max() - tt.rolling(24, min_periods=12).min()).to_numpy()]
    PHYS[u] = np.stack(feats, axis=-1).astype(np.float32)
    PHYSX[u] = back(PHYS[u], 168)                                 # placebo: one week earlier
print("Pasquill class by IST hour (unit 0, median):", [float(np.nanmedian(PHYS[0][HOUR_ALL == h, :, 5])) for h in range(0, 24, 3)])
print("ln Kp mean, winter vs summer:", round(float(np.nanmean(PHYS[0][np.isin(MONTH_ALL, [12, 1])][..., 0])), 2),
      round(float(np.nanmean(PHYS[0][np.isin(MONTH_ALL, [5, 6])][..., 0])), 2))

def phys_features(s, table):
    f = np.zeros((len(s["row"]), 9), np.float32)
    for u in range(3):
        k = s["unit"] == u
        f[k] = table[u][s["row"][k], s["station"][k]]
    return f
for s in (train, val, test, unseen):
    s["phys"], s["physX"] = phys_features(s, PHYS), phys_features(s, PHYSX)
mu, sd = np.nanmean(train["phys"], 0), np.nanstd(train["phys"], 0) + 1e-6       # training statistics
for s in (train, val, test, unseen):
    for key in ("phys", "physX"):
        s[key] = np.nan_to_num((s[key] - mu) / sd).astype(np.float32)
print("physics features ready:", train["phys"].shape, flush=True)
"""

ARMS = """ARMS = {"ctx": ([], False, "huber"), "ctx+phys": (["phys"], False, "huber"), "ctx+phys-placebo": (["physX"], False, "huber"),
        "net": (["split_stack", "mem"], True, "huber"), "net+phys": (["split_stack", "mem", "phys"], True, "huber"),
        "net+phys-placebo": (["split_stack", "mem", "physX"], True, "huber")}"""

PAIRS = """PAIRS = [("ctx+phys", "ctx"), ("ctx+phys", "ctx+phys-placebo"), ("net+phys", "net"), ("net+phys", "net+phys-placebo"),
         ("net", "ctx")]"""

VERDICT = """
# the pre-registered rule, separately for the box-alone and the network model
g = tests.set_index(["A", "B", "stations"])
def wins(a, b, limit=None):
    return all((a, b, s) in g.index and g.loc[(a, b, s), "ci_high"] < 0 and (limit is None or g.loc[(a, b, s), "rmse_change_pct"] <= limit)
               for s in ("seen", "unseen"))
verdict = pd.DataFrame([dict(model=m, beats_without=wins(f"{m}+phys", m, -0.3), beats_placebo=wins(f"{m}+phys", f"{m}+phys-placebo"))
                        for m in ("ctx", "net")]).assign(physics_helps=lambda d: d.beats_without & d.beats_placebo)
verdict.to_csv(OUT / "verdict.csv", index=False)
print(verdict.to_string())
"""


def swap(text, old, new):
    assert text.count(old) == 1, old[:60]
    return text.replace(old, new)


def build(smoke):
    nb4 = nb04_cells()
    setup = es.SETUP.replace("SMOKE = False", "SMOKE = True") if smoke else es.SETUP
    setup = setup.replace('Path("../data/6_experiments/student")', 'Path("../data/6_experiments/physics")')
    old_arms = sp.MODEL[sp.MODEL.index("ARMS = {"):sp.MODEL.index("def build")]
    model = swap(sp.MODEL, old_arms, ARMS + "\n\n")
    model = swap(model, '([s["rhat"]] if residual else [])', '([s["rhat_stack"] if "split_stack" in sides else s["rhat"]] if residual else [])')
    run = sp.RUN.replace("split_results.csv", "results.csv")
    cells = [md("# Experiment 20: a physics engine on the box (thermodynamics + stability from its own sensors)"),
             code(setup), nb4[76], nb4[79], code(es.DATA), nb4[82], code(es.SIDE), nb4[85], nb4[86], nb4[87],
             code(sp.REGION), code(sp.CLOUD), code(sp.DENOISE), code(em.MEMORY), code(f2.STACK), code(PHYS),
             code(model), code(run), code(PAIRS + em.SUMMARY), code(VERDICT)]
    return notebook([dict(c) for c in cells])
