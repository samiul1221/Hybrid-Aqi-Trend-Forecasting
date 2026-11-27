# Experiment 11 (GPU): the final combined box model on 1 M training windows (E6 + E8 + E10 in one clean table).
# E6 (split-res) and E8 (mem) were trained on the 200 000 distillation windows; E10 showed 1 M windows alone give -1.06 %.
# Every arm here is trained on the SAME 1 M random training windows (27 training stations, 2018-23), 3 seeds,
# and scored on the same seen / unseen test windows as E6 / E8:
#   ctx        box alone (S0 + ctx), no broadcast
#   split-res  + regional broadcast (LightGBM, parallel to the graph model), residual output
#   b0         + consensus filter
#   mem        + node memory (the proposed box model)
# Kill threshold (fixed before the run, docs/EXPERIMENTS.md section 7): mem beats ctx by >= 3 % RMSE with a 95 % CI
# excluding 0 on seen AND unseen stations. This also gives the direct mem-vs-ctx bootstrap that E6 + E8 lacked.
# The regional source is LightGBM (current design); if E11b (exp_gnnfirst) shows the graph model is a better source,
# only the REGION / CLOUD cells change.
from nb import nb04_cells, code, md, notebook
import exp_student as es
import exp_split as sp
import exp_memory as em

GPU = True
DATASETS = ["samiulseikh/aqi-features"]

BIG = """
# the 1 M training windows (as experiment 10) replace the 200 k ones; normalised with the same statistics
allw = pd.read_parquet(FEAT / "windows_A.parquet")
big_w = allw[(allw.split == "train") & ~allw.holdout].sample(4000 if SMOKE else 1_000_000, random_state=0).reset_index(drop=True)
del allw
train = normalise(make_set(big_w))
gc.collect()
print("training set:", train["x"].shape, "| GPUs:", tf.config.list_physical_devices("GPU"))
"""

ARMS = """ARMS = {"ctx": ([], False, "huber"), "split-res": (["split"], True, "huber"), "b0": (["split", "den"], True, "huber"),
        "mem": (["split", "den", "mem"], True, "huber")}"""

PAIRS = """PAIRS = [("mem", "ctx"), ("b0", "ctx"), ("split-res", "ctx"), ("b0", "split-res"), ("mem", "b0")]"""

VERDICT = """
# the pre-registered verdict: mem vs ctx <= -3 % RMSE and CI entirely below 0, seen AND unseen
v = tests[(tests.A == "mem") & (tests.B == "ctx")].set_index("stations")
keep = all(v.loc[s, "rmse_change_pct"] <= -3 and v.loc[s, "ci_high"] < 0 for s in ("seen", "unseen"))
print("VERDICT:", "mem KEPT (>= 3 % better than ctx, CI excludes 0)" if keep else "mem does NOT pass the 3 % threshold")
pd.DataFrame([dict(rule="mem vs ctx <= -3 % RMSE, CI < 0, seen and unseen", passed=keep)]).to_csv(OUT / "verdict.csv", index=False)
"""


def swap(text, old, new):
    assert text.count(old) == 1, old[:60]
    return text.replace(old, new)


def build(smoke):
    nb4 = nb04_cells()
    setup = es.SETUP.replace("SMOKE = False", "SMOKE = True") if smoke else es.SETUP
    setup = setup.replace('Path("../data/6_experiments/student")', 'Path("../data/6_experiments/final")')
    old_arms = sp.MODEL[sp.MODEL.index("ARMS = {"):sp.MODEL.index("def build")]
    model = swap(sp.MODEL, old_arms, ARMS + "\n\n")
    run = sp.RUN.replace("split_results.csv", "results.csv")
    cells = [md("# Experiment 11: final combined box model (split-res + consensus + memory) on 1 M training windows"),
             code(setup), nb4[76], nb4[79], code(es.DATA), nb4[82], code(es.SIDE), code(BIG), nb4[85], nb4[86], nb4[87],
             code(sp.REGION), code(sp.CLOUD), code(sp.DENOISE), code(em.MEMORY), code(model), code(run),
             code(PAIRS + em.SUMMARY), code(VERDICT)]
    return notebook([dict(c) for c in cells])
