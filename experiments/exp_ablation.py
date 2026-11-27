# Ablation study (GPU, data v2): does EVERY component of the proposed box model really contribute?
# For each component, two tests against the full model (same 1 M windows, same seeds 0-2, same test windows):
#   REMOVE it        ("-X")         the model without the component: if full is not better, the component adds nothing
#   PLACEBO for it   ("X-placebo")  the SAME number and kind of inputs, but the information is wrong (another node,
#                                   or one week earlier). If full is not better than its placebo, the "gain" came from
#                                   extra inputs / parameters, not from the information: a hoax.
# Full model = memory + consensus + regional forecast (LightGBM stacked on the GNN) with residual output, 1 M windows.
# (Fault-augmented training is a robustness choice, tested separately in E13 and in exp_final2.)
#   arm                inputs (besides window + ctx)            residual on        tests
#   full               split_stack, den, mem                    rhat_stack
#   -memory            split_stack, den                         rhat_stack         node memory
#   memory-placebo     split_stack, den, memX (another node)    rhat_stack
#   -consensus         split_stack, mem                         rhat_stack         consensus filter
#   consensus-placebo  split_stack, denX (another node), mem    rhat_stack
#   -forecast          level gaps only, den, mem                no                 regional forecast (broadcast)
#   forecast-placebo   forecast of one week earlier, den, mem   shifted forecast
#   -gnn               split (LightGBM only), den, mem          rhat (LightGBM)    GNN in the cloud
#   -residual          split_stack, den, mem                    no                 residual (split) output
#   -data              as full, trained on the 200 k windows    rhat_stack         1 M training windows
#   ctx                nothing                                  no                 (reference: the box alone)
# PRE-REGISTERED RULE (written before the run, not changed afterwards):
#   a component CONTRIBUTES if full beats "-X" with the 95 % CI of the RMSE change entirely below 0 on seen AND
#   unseen stations, AND (memory, consensus, forecast) full also beats "X-placebo" the same way.
#   Also reported: whether it survives a Bonferroni correction for the 10 comparisons (99.75 % CI below 0).
#   Week-block paired bootstrap (4000 resamples) on the mean forecast of the 3 seeds, as in E6-E16.
from nb import nb04_cells, code, md, notebook
import exp_student as es
import exp_split as sp
import exp_memory as em
import exp_final as e11
import exp_final2 as f2

GPU = True
DATASETS = ["samiulseikh/aqi-features"]
KERNELS = ["samiulseikh/aqi-exp-gnnreg"]

KEEP_SMALL = """
# keep the 200 k distillation windows (for the "-data" arm) before the 1 M windows replace `train`
small = train
"""

PLACEBO = """
# extra inputs of the ablation arms: placebos (another node / one week earlier) and the level gaps alone
def den_placebo(s):
    f = np.zeros((len(s["row"]), 3), np.float32)
    for u in range(3):
        k = s["unit"] == u
        r, j = s["row"][k], SWAP[s["station"][k]]                  # the consensus level of ANOTHER node
        d = DEN[u]
        f[k] = np.nan_to_num(np.column_stack([d[r, j] - S25[u][r, j], (d[r, j] - d[r - 1, j]) * 3, (d[r, j] - d[r - 3, j]) * 3]))
    return f

SHIFT = {u: np.roll(STK[u], 168, axis=0) for u in range(3)}         # the regional forecast made one week earlier
def shifted_features(s):
    f, rh = np.zeros((len(s["row"]), 8), np.float32), np.zeros((len(s["row"]), 6), np.float32)
    for u in range(3):
        k = s["unit"] == u
        r, i = s["row"][k], s["station"][k]
        rh[k] = np.nan_to_num(SHIFT[u][r])
        f[k] = np.nan_to_num(np.column_stack([SHIFT[u][r] * 3, R25[u][r] - S25[u][r, i], R10[u][r] - S10[u][r, i]]))
    return f, rh

small.update(net_features(small))                                 # the 200 k set did not go through the cells above
small["base"] = base_pm(small)
small["w"] = aqi_weight(small)                                   # (needs "base" first)
small["mem"], small["memX"] = mem_features(small), mem_features(small, swap=True)
small["split_stack"], small["rhat_stack"] = stack_features(small)
for s in (train, val, test, unseen, small):
    s["denX"] = den_placebo(s)
    s["split_shift"], s["rhat_shift"] = shifted_features(s)
    s["gaps"] = s["split_stack"][:, 6:]                              # region-minus-own level gaps, no forecast
print("placebo inputs ready", flush=True)
"""

ARMS = """ARMS = {
    "full": (["split_stack", "den", "mem"], "rhat_stack", "huber"),
    "-memory": (["split_stack", "den"], "rhat_stack", "huber"),
    "memory-placebo": (["split_stack", "den", "memX"], "rhat_stack", "huber"),
    "-consensus": (["split_stack", "mem"], "rhat_stack", "huber"),
    "consensus-placebo": (["split_stack", "denX", "mem"], "rhat_stack", "huber"),
    "-forecast": (["gaps", "den", "mem"], None, "huber"),
    "forecast-placebo": (["split_shift", "den", "mem"], "rhat_shift", "huber"),
    "-gnn": (["split", "den", "mem"], "rhat", "huber"),
    "-residual": (["split_stack", "den", "mem"], None, "huber"),
    "-data": (["split_stack", "den", "mem"], "rhat_stack", "huber"),
    "ctx": ([], None, "huber")}"""

RUN = """
# train every arm x seed ("-data" on the 200 k windows, all others on the same 1 M windows)
rows, preds = [], {}
big = train
for seed in SEEDS:
    for arm in ARMS:
        if time.time() - NOTEBOOK_START > 11 * 3600:
            continue
        start = time.time()
        train = small if arm == "-data" else big                   # build / train_arm read the global `train`
        model = train_arm(arm, seed)
        for name, s in (("seen", test), ("unseen", unseen)):
            p = model.predict(inputs_of(arm, s), batch_size=4096, verbose=0)
            preds[(arm, seed, name)] = p
            rows.append(dict(arm=arm, seed=seed, stations=name, minutes=round((time.time() - start) / 60, 1), **metrics(p, s)))
        print(rows[-2], flush=True)
        pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)
        del model
        gc.collect()
train = big
"""

SUMMARY = """
# mean over seeds; week-block paired bootstrap: full vs every ablation arm (95 % and Bonferroni 99.75 % CI)
res = pd.DataFrame(rows)
print(res.groupby(["stations", "arm"])[["skill", "skill_pm25_h1", "direction_acc", "category_acc"]].agg(["mean", "std"]).round(2).to_string())
def mean_pred(arm, name):
    return np.mean([preds[k] for k in preds if k[0] == arm and k[2] == name], axis=0)
def boot(a, b, name, n=4000):
    s = test if name == "seen" else unseen
    week = (s["row"] - s["row"].min()) // 168
    sa = np.bincount(week, ((mean_pred(a, name) - s["y"]) ** 2).sum(1))
    sb = np.bincount(week, ((mean_pred(b, name) - s["y"]) ** 2).sum(1))
    sa, sb = sa[sb > 0], sb[sb > 0]
    idx = np.random.default_rng(0).integers(0, len(sa), (n, len(sa)))
    d = 100 * (np.sqrt(sa[idx].sum(1) / sb[idx].sum(1)) - 1)
    return dict(A=a, B=b, stations=name, rmse_change_pct=round(100 * (np.sqrt(sa.sum() / sb.sum()) - 1), 3),
                ci_low=round(np.percentile(d, 2.5), 3), ci_high=round(np.percentile(d, 97.5), 3),
                bonf_low=round(np.percentile(d, 0.25), 3), bonf_high=round(np.percentile(d, 99.75), 3))
done = {k[0] for k in preds}
tests = pd.DataFrame([boot("full", b, name) for name in ("seen", "unseen") for b in ARMS if b != "full" and b in done and "full" in done])
tests.to_csv(OUT / "bootstrap.csv", index=False)
print("A = full; negative = full has the smaller error; CI entirely below 0 = the removed / faked part really helps")
print(tests.to_string())
"""

VERDICT = """
# the pre-registered verdict, one line per component
g = tests.set_index(["B", "stations"])
def beats(b, col="ci_high"):
    return all((b, s) in g.index and g.loc[(b, s), col] < 0 for s in ("seen", "unseen"))
COMPONENTS = [("node memory", "-memory", "memory-placebo"), ("consensus filter", "-consensus", "consensus-placebo"),
              ("regional forecast", "-forecast", "forecast-placebo"), ("GNN in the cloud", "-gnn", None),
              ("residual output", "-residual", None), ("1 M training windows", "-data", None)]
verdict = []
for comp, minus, placebo in COMPONENTS:
    v = dict(component=comp, beats_removed=beats(minus), beats_placebo=beats(placebo) if placebo else None,
             change_vs_removed_seen=g.loc[(minus, "seen"), "rmse_change_pct"] if (minus, "seen") in g.index else None,
             change_vs_removed_unseen=g.loc[(minus, "unseen"), "rmse_change_pct"] if (minus, "unseen") in g.index else None,
             survives_bonferroni=beats(minus, "bonf_high") and (beats(placebo, "bonf_high") if placebo else True))
    v["contributes"] = bool(v["beats_removed"] and (v["beats_placebo"] in (True, None)))
    verdict.append(v)
verdict = pd.DataFrame(verdict)
verdict.to_csv(OUT / "verdict.csv", index=False)
print(verdict.to_string())
"""


def swap(text, old, new):
    assert text.count(old) == 1, old[:60]
    return text.replace(old, new)


def build(smoke):
    nb4 = nb04_cells()
    setup = es.SETUP.replace("SMOKE = False", "SMOKE = True") if smoke else es.SETUP
    setup = setup.replace('Path("../data/6_experiments/student")', 'Path("../data/6_experiments/ablation")')
    old_arms = sp.MODEL[sp.MODEL.index("ARMS = {"):sp.MODEL.index("def build")]
    model = swap(sp.MODEL, old_arms, ARMS + "\n\n")
    model = swap(model, '([s["rhat"]] if residual else [])', '([s[residual]] if residual else [])')   # residual = which forecast
    metrics = sp.RUN[:sp.RUN.index("rows, preds = [], {}")]
    cells = [md("# Ablation study: remove each component, and replace it with a placebo"),
             code(setup), nb4[76], nb4[79], code(es.DATA), nb4[82], code(es.SIDE), code(KEEP_SMALL), code(e11.BIG),
             nb4[85], nb4[86], nb4[87], code(sp.REGION), code(sp.CLOUD), code(sp.DENOISE), code(em.MEMORY),
             code(f2.STACK), code(PLACEBO), code(model), code(metrics + RUN), code(SUMMARY), code(VERDICT)]
    return notebook([dict(c) for c in cells])
