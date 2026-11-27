# Experiment 17 (CPU): is node memory real, or an artefact of the simulator's humidity error?
# Audit (23 Nov): ~46 % of the per-clock-hour offset pattern that node memory learns comes from the SIMULATED PM sensor
# error, mostly humidity growth (Delhi's RH has a strong daily cycle), ~54 % from real CPCB patterns. A real box may
# have a different humidity error, so the memory gain could be partly a simulator assumption.
# Test: the SAME notebook runs twice, on two versions of the simulated boxes that differ ONLY in the humidity error:
#   normal  data v2 (simulator.HUMIDITY_ERROR = 1): Kaggle samiulseikh/aqi-exp-humidity, dataset aqi-features
#   off     the ESP32's humidity correction made PERFECT (HUMIDITY_ERROR = 0): samseikh/aqi-exp-humidity, dataset
#           aqi-features-h0 (data/4_features_h0, built from data/3_sensors_h0; everything else bit-identical)
# Arms (E6 box model, LightGBM broadcast as E8, 200 k windows, 3 seeds; no consensus, as in the final design):
#   ctx, split-res (no memory), mem (+ node memory), mem-placebo (+ the memory table of ANOTHER node)
# PRE-REGISTERED RULE (written before either run):
#   memory is REAL if, with the humidity error OFF, mem beats split-res by <= -0.3 % RMSE with the 95 % CI below 0 on
#   seen AND unseen stations, AND beats mem-placebo with the CI below 0 on both.
#   Also reported: gain(off) / gain(normal). Below 0.5 = most of the memory gain is a simulator effect.
from nb import nb04_cells, code, md, notebook
import exp_student as es
import exp_split as sp
import exp_memory as em

GPU = False
DATASETS = ["samiulseikh/aqi-features"]          # the "off" run uses --data aqi-features-h0

ARMS = """ARMS = {"ctx": ([], False, "huber"), "split-res": (["split"], True, "huber"), "mem": (["split", "mem"], True, "huber"),
        "mem-placebo": (["split", "memX"], True, "huber")}"""

PAIRS = """PAIRS = [("mem", "split-res"), ("mem", "mem-placebo"), ("split-res", "ctx"), ("mem", "ctx")]"""

VERDICT = """
# the pre-registered rule (judged on the humidity-OFF run; on the normal run it is the reference)
g = tests.set_index(["A", "B", "stations"])
def below(a, b, limit=None):
    return all((a, b, s) in g.index and g.loc[(a, b, s), "ci_high"] < 0 and (limit is None or g.loc[(a, b, s), "rmse_change_pct"] <= limit)
               for s in ("seen", "unseen"))
real = bool(below("mem", "split-res", -0.3) and below("mem", "mem-placebo"))
gain = {s: g.loc[("mem", "split-res", s), "rmse_change_pct"] for s in ("seen", "unseen")}
print("memory gain (% RMSE, mem vs split-res):", gain, "| rule passed on this data:", real)
pd.DataFrame([dict(rule="mem vs split-res <= -0.3 % and vs mem-placebo, CI < 0, seen and unseen", passed=real,
                   gain_seen=gain["seen"], gain_unseen=gain["unseen"])]).to_csv(OUT / "verdict.csv", index=False)
"""


def swap(text, old, new):
    assert text.count(old) == 1, old[:60]
    return text.replace(old, new)


def build(smoke):
    nb4 = nb04_cells()
    setup = es.SETUP.replace("SMOKE = False", "SMOKE = True") if smoke else es.SETUP
    setup = setup.replace('Path("../data/6_experiments/student")', 'Path("../data/6_experiments/humidity")')
    old_arms = sp.MODEL[sp.MODEL.index("ARMS = {"):sp.MODEL.index("def build")]
    model = swap(sp.MODEL, old_arms, ARMS + "\n\n")
    run = sp.RUN.replace("split_results.csv", "results.csv")
    cells = [md("# Experiment 17: node memory with and without the simulator's humidity error"),
             code(setup), nb4[76], nb4[79], code(es.DATA), nb4[82], code(es.SIDE), nb4[85], nb4[86], nb4[87],
             code(sp.REGION), code(sp.CLOUD), code(sp.DENOISE), code(em.MEMORY), code(model), code(run),
             code(PAIRS + em.SUMMARY), code(VERDICT)]
    return notebook([dict(c) for c in cells])
