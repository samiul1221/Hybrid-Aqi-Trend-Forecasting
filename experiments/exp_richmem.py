# Idea 22 (CPU, data v2): RICHER NODE MEMORY. Memory is the box's strongest own component (ABLATION −1.0 %, E17: real,
# not a simulator artefact). Today it keeps ONE table: the box's usual offset from the region per clock hour. A site's
# habits also depend on the DAY TYPE (weekday traffic vs weekend) and on the WIND DIRECTION (a road or a market on one
# side: when the wind comes from there, the box reads above the city). Two extra tables, built the same way
# (EWMA over the past occurrences of the same condition, the current hour excluded: no future):
#   week  offset table per (clock hour, weekday / weekend): surprise o_t - M_week(t), profile M_week(t+h) - M_week(t)
#         (day type and clock of t+h are known in advance)                                                   8 numbers
#   wind  offset table per regional wind sector (8 sectors + calm, from ERA5; the cloud sends it as 1 extra byte, the
#         box's fans measure speed only): surprise o_t - M_wind(t), and M_wind(t) - M_hour(t)                4 numbers
# Arms (E6 box model, LightGBM broadcast, 200 k windows, 3 seeds; no consensus, as in architecture v4):
#   split-res, mem (today's memory), mem+week, mem+wind, mem+all, mem+all-placebo (same tables built with the day type
#   of 3 days earlier and the wind sector of one week earlier: same numbers, wrong condition)
# PRE-REGISTERED RULE (written before the run): richer memory is kept if mem+all beats mem by <= -0.3 % RMSE with the
#   95 % CI below 0 on seen AND unseen stations, AND beats mem+all-placebo with the CI below 0 on both.
from nb import nb04_cells, code, md, notebook
import exp_student as es
import exp_split as sp
import exp_memory as em

GPU = False
DATASETS = ["samiulseikh/aqi-features"]

RICH = """
# the two extra memory tables per unit, and their features
IST = pd.to_datetime(g0["ts"], unit="s", utc=True).tz_convert("Asia/Kolkata")
HOUR, WEEKEND = g0["ist_hour"], np.asarray(IST.dayofweek) >= 5      # (works whatever type pandas returns)
U_REG, V_REG = np.nanmean(W[:, TRAIN_ST, 3], 1), np.nanmean(W[:, TRAIN_ST, 4], 1)      # ERA5 regional wind now
SECTOR = (((np.degrees(np.arctan2(U_REG, V_REG)) % 360) + 22.5) // 45).astype(int) % 8
SECTOR = np.where(np.hypot(U_REG, V_REG) < 0.5, 8, SECTOR)                                # 8 = calm
def back(a, k):                                   # the label k hours earlier (placebo: the wrong condition)
    return np.concatenate([a[:k], a[:-k]])

def cond_usual(off, cond, halflife):
    # EWMA over the PAST occurrences of the same condition value (shift(1): the current row is not included)
    out = np.full_like(off, np.nan)
    for c in np.unique(cond):
        rows = np.flatnonzero(cond == c)
        out[rows] = pd.DataFrame(off[rows]).ewm(halflife=halflife, ignore_na=True).mean().shift(1).to_numpy()
    return out

WEEK_COND, WIND_COND = HOUR + 24 * WEEKEND, SECTOR
WEEK_X, WIND_X = HOUR + 24 * back(WEEKEND, 72), back(SECTOR, 168)                         # placebo labels
RICHMEM = {}
for u in range(3):
    o25, o10, m25, m10 = MEM[u]
    RICHMEM[u] = {name: (cond_usual(o25, cond, hl), cond_usual(o10, cond, hl))
                  for name, cond, hl in (("week", WEEK_COND, 10), ("wind", WIND_COND, 48), ("weekX", WEEK_X, 10), ("windX", WIND_X, 48))}

def rich_features(s, week_key, wind_key):
    fw, fd = np.zeros((len(s["row"]), 8), np.float32), np.zeros((len(s["row"]), 4), np.float32)
    for u in range(3):
        k = s["unit"] == u
        r, i = s["row"][k], s["station"][k]
        o25, o10, m25, m10 = MEM[u]
        w25, w10 = RICHMEM[u][week_key]
        d25, d10 = RICHMEM[u][wind_key]
        fw[k] = np.nan_to_num(np.column_stack([o25[r, i] - w25[r, i], o10[r, i] - w10[r, i]] +
                                              [(w[r + h, i] - w[r, i]) * 3 for w in (w25, w10) for h in (1, 2, 3)]))
        fd[k] = np.nan_to_num(np.column_stack([o25[r, i] - d25[r, i], o10[r, i] - d10[r, i],
                                               d25[r, i] - m25[r, i], d10[r, i] - m10[r, i]]))
    return fw, fd

for s in (train, val, test, unseen):
    s["week"], s["wind"] = rich_features(s, "week", "wind")
    s["weekX"], s["windX"] = rich_features(s, "weekX", "windX")
print("rich memory features, mean |value|: week", np.abs(train["week"]).mean(0).round(3), "| wind", np.abs(train["wind"]).mean(0).round(3), flush=True)
"""

ARMS = """ARMS = {"split-res": (["split"], True, "huber"), "mem": (["split", "mem"], True, "huber"),
        "mem+week": (["split", "mem", "week"], True, "huber"), "mem+wind": (["split", "mem", "wind"], True, "huber"),
        "mem+all": (["split", "mem", "week", "wind"], True, "huber"),
        "mem+all-placebo": (["split", "mem", "weekX", "windX"], True, "huber")}"""

PAIRS = """PAIRS = [("mem+all", "mem"), ("mem+all", "mem+all-placebo"), ("mem+week", "mem"), ("mem+wind", "mem"), ("mem", "split-res")]"""

VERDICT = """
# the pre-registered rule
g = tests.set_index(["A", "B", "stations"])
def below(a, b, limit=None):
    return all((a, b, s) in g.index and g.loc[(a, b, s), "ci_high"] < 0 and (limit is None or g.loc[(a, b, s), "rmse_change_pct"] <= limit)
               for s in ("seen", "unseen"))
kept = bool(below("mem+all", "mem", -0.3) and below("mem+all", "mem+all-placebo"))
print("VERDICT:", "richer memory KEPT" if kept else "richer memory fails")
pd.DataFrame([dict(rule="mem+all vs mem <= -0.3 % and vs placebo, CI < 0, seen and unseen", passed=kept)]).to_csv(OUT / "verdict.csv", index=False)
"""


def swap(text, old, new):
    assert text.count(old) == 1, old[:60]
    return text.replace(old, new)


def build(smoke):
    nb4 = nb04_cells()
    setup = es.SETUP.replace("SMOKE = False", "SMOKE = True") if smoke else es.SETUP
    setup = setup.replace('Path("../data/6_experiments/student")', 'Path("../data/6_experiments/richmem")')
    old_arms = sp.MODEL[sp.MODEL.index("ARMS = {"):sp.MODEL.index("def build")]
    model = swap(sp.MODEL, old_arms, ARMS + "\n\n")
    run = sp.RUN.replace("split_results.csv", "results.csv")
    cells = [md("# Idea 22: richer node memory (weekday / weekend and wind-sector offset tables)"),
             code(setup), nb4[76], nb4[79], code(es.DATA), nb4[82], code(es.SIDE), nb4[85], nb4[86], nb4[87],
             code(sp.REGION), code(sp.CLOUD), code(sp.DENOISE), code(em.MEMORY), code(RICH), code(model), code(run),
             code(PAIRS + em.SUMMARY), code(VERDICT)]
    return notebook([dict(c) for c in cells])
