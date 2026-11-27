# Idea 23, proper test (CPU, data v2): ON-DEVICE ADAPTATION with DENSE hourly forecasts.
# The laptop test (e23_adapt.py) failed, but it only had ~1.4 saved forecasts per box per day; a real box forecasts
# every hour. Here: train the v4-style box model (memory + regional broadcast, 200 k windows, seed 0), then forecast
# EVERY hour of 2024 (val) and 2025-26 (test) for every station of unit 0 (27 seen + 5 unseen). A box sees its own
# error h hours after each forecast: e = (own sensor ln PM at t'+h - at t') - forecast. It adds lam x a bias:
#   bias(t) = EWMA of its errors already known at t (t' + h <= t - 1), halflife hl in {6, 24, 168} hours, or
#   per clock hour (EWMA over the same clock hour on past days, halflife 7 days)
# lam in {0, 0.1, ..., 1} and the variant are chosen on 2024; scored on 2025-26 against the TRUE change.
# Placebo: the bias of ANOTHER box (stations rolled by 7).
# PRE-REGISTERED (written before the run): kept if the chosen variant beats the model by <= -0.3 % RMSE with the 95 % CI
#   below 0 on seen AND unseen stations, and beats its placebo.
from nb import nb04_cells, code, md, notebook
import exp_student as es
import exp_split as sp
import exp_memory as em

GPU = False
DATASETS = ["samiulseikh/aqi-features"]

ARMS = """ARMS = {"model": (["split", "mem"], True, "huber")}"""

DENSE = """
# train the box model once (seed 0), then forecast EVERY hour of val + test for every station of unit 0
model = train_arm("model", SEEDS[0])
pool = pd.read_parquet(FEAT / "windows_A.parquet")
dense_w = pool[(pool.unit == 0) & pool.split.isin(["val", "test"]) & (pool.row < len(grids[0]["ts"]) - H)].sort_values(["station", "row"]).reset_index(drop=True)
if SMOKE:
    dense_w = dense_w[dense_w.station.isin([0, 1, 2])].groupby("station").head(600).reset_index(drop=True)
del pool
parts = []
for i in range(0, len(dense_w), 200_000):                      # in chunks (memory)
    s = normalise(make_set(dense_w.iloc[i:i + 200_000].reset_index(drop=True)))
    s.update(net_features(s))
    s["mem"] = mem_features(s)
    parts.append(dict(pred=model.predict(inputs_of("model", s), batch_size=4096, verbose=0), y=s["y"],
                      row=s["row"], station=s["station"]))
D = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
D["split"] = SPLIT[D["row"]]
D["holdout"] = g0["holdout"][D["station"]]
print("dense forecasts:", len(D["y"]), "| per station-hour coverage of val+test:", round(len(D["y"]) / (NS * ((SPLIT == "val") | (SPLIT == "test")).sum()), 3), flush=True)
"""

ADAPT = """
# the box's own errors and the bias it can know at every hour; choose the variant on 2024, score on 2025-26
HH = [1, 2, 3, 1, 2, 3]
SENS = S25[0], S10[0]                                           # the box's own sensor ln PM (unit 0)
T_ALL_ = len(SPLIT)
PRED = np.full((T_ALL_, NS, 6), np.nan); TRUE = np.full((T_ALL_, NS, 6), np.nan)
PRED[D["row"], D["station"]] = D["pred"]; TRUE[D["row"], D["station"]] = D["y"]
ERR = np.full_like(PRED, np.nan)
for j in range(6):
    s = SENS[0] if j < 3 else SENS[1]
    own = np.full((T_ALL_, NS), np.nan)
    own[:-HH[j]] = s[HH[j]:] - s[:-HH[j]]
    ERR[:, :, j] = own - PRED[:, :, j]

def bias_table(variant, partner=None):
    b = np.zeros_like(PRED)
    for j in range(6):
        e = ERR[:, :, j] if partner is None else ERR[:, partner, j]
        known = np.full_like(e, np.nan)
        known[HH[j] + 1:] = e[:-(HH[j] + 1)]                       # an error is usable 1 h after it is known
        df = pd.DataFrame(known)
        if variant == "clock":
            out = np.full_like(e, np.nan)
            for c in range(24):
                rows = np.flatnonzero(g0["ist_hour"] == c)
                out[rows] = df.iloc[rows].ewm(halflife=7, ignore_na=True).mean().to_numpy()
        else:
            out = df.ewm(halflife=variant, ignore_na=True).mean().to_numpy()
        b[:, :, j] = np.nan_to_num(out)
    return b

def rmse_on(mask, add):
    k = mask & np.isfinite(TRUE[..., 0]) & np.isfinite(PRED[..., 0])
    return float(np.sqrt(np.mean((PRED[k] + add[k] - TRUE[k]) ** 2)))

VAL, TEST = (SPLIT == "val")[:, None] & ~g0["holdout"][None], (SPLIT == "test")[:, None] & np.ones(NS, bool)[None]
LAMS = np.round(np.arange(0, 1.01, 0.1), 1)
choices = []
for variant in (6, 24, 168, "clock"):
    b = bias_table(variant)
    for lam in LAMS:
        choices.append(dict(variant=str(variant), lam=lam, val_rmse=rmse_on(VAL, lam * b)))
choices = pd.DataFrame(choices)
choices.to_csv(OUT / "adapt_choices.csv", index=False)
best = choices.loc[choices.val_rmse.idxmin()]
print("best on 2024:", best.to_dict(), "| lam = 0:", round(float(choices[choices.lam == 0].val_rmse.iloc[0]), 5), flush=True)
variant = best.variant if best.variant == "clock" else int(best.variant)
B = best.lam * bias_table(variant)
PARTNER = np.roll(np.arange(NS), 7)
BX = best.lam * bias_table(variant, PARTNER)

def boot(add_a, add_b, stations):
    k = (SPLIT == "test")[:, None] & (g0["holdout"] if stations == "unseen" else ~g0["holdout"])[None]
    k = k & np.isfinite(TRUE[..., 0]) & np.isfinite(PRED[..., 0])
    t, n = np.nonzero(k)
    if len(t) == 0:                                             # (smoke test: no station of this kind)
        return dict(stations=stations, change_pct=np.nan, ci_low=np.nan, ci_high=np.nan)
    week = (t - t.min()) // 168
    sa = np.bincount(week, ((PRED[t, n] + add_a[t, n] - TRUE[t, n]) ** 2).sum(1))
    sb = np.bincount(week, ((PRED[t, n] + add_b[t, n] - TRUE[t, n]) ** 2).sum(1))
    sa, sb = sa[sb > 0], sb[sb > 0]
    idx = np.random.default_rng(0).integers(0, len(sa), (4000, len(sa)))
    d = 100 * (np.sqrt(sa[idx].sum(1) / sb[idx].sum(1)) - 1)
    return dict(stations=stations, change_pct=round(100 * (np.sqrt(sa.sum() / sb.sum()) - 1), 3),
                ci_low=round(np.percentile(d, 2.5), 3), ci_high=round(np.percentile(d, 97.5), 3))
ZERO = np.zeros_like(PRED)
res = pd.DataFrame([dict(compare="adapted vs model", **boot(B, ZERO, s)) for s in ("seen", "unseen")] +
                   [dict(compare="adapted vs placebo", **boot(B, BX, s)) for s in ("seen", "unseen")])
res.to_csv(OUT / "adapt_results.csv", index=False)
print(res.to_string())
g = res.set_index(["compare", "stations"])
kept = bool(best.lam > 0 and all(bool(g.loc[("adapted vs model", s), "change_pct"] <= -0.3) and bool(g.loc[("adapted vs model", s), "ci_high"] < 0)
                                 and bool(g.loc[("adapted vs placebo", s), "ci_high"] < 0) for s in ("seen", "unseen")))
print("VERDICT:", "on-device adaptation KEPT" if kept else "on-device adaptation fails")
pd.DataFrame([dict(rule="adapted vs model <= -0.3 %, CI < 0, and vs placebo, seen and unseen", passed=kept,
                   variant=str(variant), lam=best.lam)]).to_csv(OUT / "verdict.csv", index=False)
"""


def swap(text, old, new):
    assert text.count(old) == 1, old[:60]
    return text.replace(old, new)


def build(smoke):
    nb4 = nb04_cells()
    setup = es.SETUP.replace("SMOKE = False", "SMOKE = True") if smoke else es.SETUP
    setup = setup.replace('Path("../data/6_experiments/student")', 'Path("../data/6_experiments/adapt")')
    old_arms = sp.MODEL[sp.MODEL.index("ARMS = {"):sp.MODEL.index("def build")]
    model = swap(sp.MODEL, old_arms, ARMS + "\n\n")
    cells = [md("# Idea 23 (proper): on-device adaptation with dense hourly forecasts"),
             code(setup), nb4[76], nb4[79], code(es.DATA), nb4[82], code(es.SIDE), nb4[85], nb4[86], nb4[87],
             code(sp.REGION), code(sp.CLOUD), code(sp.DENOISE), code(em.MEMORY), code(model), code(DENSE), code(ADAPT)]
    return notebook([dict(c) for c in cells])
