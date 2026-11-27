# Experiment 12 (CPU): TWO MODELS ON THE BOX, the fix for E9 ("robustness has a price").
# E9: one model trained for every broadcast age (0..6 h, 15 % missing) is weak when the broadcast is fresh, and its
# residual output makes a missing broadcast harmful. Two ways out, compared here:
#   ctx       box alone (no broadcast)                                  -> what the box falls back to
#   fresh     split-res trained ONLY with fresh broadcasts (age 0)      -> the best fresh model
#   mostly    ONE split-res model trained with mostly-fresh ages: 70 % age 0, 15 % age 1-2 h, 15 % missing
#   switch0   TWO models on the box: fresh when the broadcast is 0 h old, ctx otherwise   (no extra training:
#   switch1   the same, fresh up to 1 h old                                                built from the saved forecasts)
# Broadcast = E9 "short" format (+1..+3 h; at age a only horizons a + h <= 3 still exist, flags tell the model).
# The box model is the E9 split-res (no consensus / memory), so the numbers compare directly with E9.
# Keep rule per candidate (mostly, switch0, switch1), fixed before the run (docs/EXPERIMENTS.md section 7):
#   at age 0 RMSE within +0.2 % of fresh  AND  with a missing broadcast RMSE within +0.1 % of ctx, seen AND unseen.
# Flash cost (reported, not tested): switch* stores two models (~2 x 15 k parameters), mostly one.
from nb import nb04_cells, code, md, notebook
import exp_student as es
import exp_split as sp
import exp_buffer as eb
from exp_memory import swap

GPU = False
DATASETS = ["samiulseikh/aqi-features"]

ARMS = """ARMS = {"ctx": ([], False, "huber"), "fresh": (["split"], True, "huber"), "mostly": (["split"], True, "huber")}
HMAX.update(fresh=3, mostly=3)                                     # both use the +1..+3 h broadcast (E9 "short")"""

RUN = """
# train every arm x seed with its own age mix, then score it at every broadcast age
AGES = [0, 1, 2, 3, 6, -1]
def train_ages(arm, n):
    if arm == "fresh":
        return np.zeros(n, int)
    u = rng.random(n)                                              # mostly: 70 % fresh, 15 % 1-2 h old, 15 % missing
    return np.where(u < 0.70, 0, np.where(u < 0.85, rng.integers(1, 3, n), -1))
def skill(p, s):
    return 100 * (1 - np.sqrt(((p - s["y"]) ** 2).mean() / (s["y"] ** 2).mean()))
rows, preds = [], {}
for seed in SEEDS:
    for arm in ARMS:
        if time.time() - NOTEBOOK_START > 11 * 3600:
            continue
        start = time.time()
        train = aged(BASE["train"], arm, train_ages(arm, len(BASE["train"]["y"])))       # build / train_arm read these
        val = aged(BASE["val"], arm, train_ages(arm, len(BASE["val"]["y"])))
        model = train_arm(arm, seed)
        for name, s0 in (("seen", test), ("unseen", unseen)):
            for age in AGES:
                s = aged(s0, arm, np.full(len(s0["y"]), age))
                preds[(arm, seed, name, age)] = model.predict(inputs_of(arm, s), batch_size=4096, verbose=0)
        print(arm, seed, round((time.time() - start) / 60, 1), "min", flush=True)
        del model
        gc.collect()

# the two-model box: fresh model while the broadcast is young enough, ctx model otherwise (same seeds)
for limit in (0, 1):
    for (arm, seed, name, age) in [k for k in preds if k[0] == "fresh"]:
        use_fresh = 0 <= age <= limit
        preds[(f"switch{limit}", seed, name, age)] = preds[("fresh" if use_fresh else "ctx", seed, name, age)]
for (arm, seed, name, age), p in preds.items():
    rows.append(dict(arm=arm, seed=seed, stations=name, age=age, skill=skill(p, test if name == "seen" else unseen)))
pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)
"""

SUMMARY = """
# mean over seeds; week-block paired bootstrap; then the keep rule for every candidate
res = pd.DataFrame(rows)
print(res.groupby(["stations", "arm", "age"]).skill.mean().unstack("age").round(2).to_string())
def mean_pred(arm, name, age):
    return np.mean([preds[k] for k in preds if k[0] == arm and k[2] == name and k[3] == age], axis=0)
def boot(a, b, name, age, n=4000):
    s = test if name == "seen" else unseen
    week = (s["row"] - s["row"].min()) // 168
    sa = np.bincount(week, ((mean_pred(a, name, age) - s["y"]) ** 2).sum(1))
    sb = np.bincount(week, ((mean_pred(b, name, age) - s["y"]) ** 2).sum(1))
    sa, sb = sa[sb > 0], sb[sb > 0]
    idx = np.random.default_rng(0).integers(0, len(sa), (n, len(sa)))
    d = 100 * (np.sqrt(sa[idx].sum(1) / sb[idx].sum(1)) - 1)
    return dict(A=a, B=b, stations=name, age=age, rmse_change_pct=round(100 * (np.sqrt(sa.sum() / sb.sum()) - 1), 3),
                ci_low=round(np.percentile(d, 2.5), 3), ci_high=round(np.percentile(d, 97.5), 3))
done = {k[0] for k in preds}
PAIRS = [(c, ref) for c in ("mostly", "switch0", "switch1") for ref in ("fresh", "ctx")] + [("fresh", "ctx"), ("mostly", "switch1")]
tests = pd.DataFrame([boot(a, b, name, age) for name in ("seen", "unseen") for a, b in PAIRS for age in AGES
                      if a in done and b in done])
tests.to_csv(OUT / "bootstrap.csv", index=False)
print("negative = A has the smaller error than B; CI containing 0 = no real difference")
print(tests.to_string())

g = tests.set_index(["A", "B", "stations", "age"]).rmse_change_pct
verdict = [dict(candidate=c, fresh_ok=all(g[(c, "fresh", s, 0)] <= 0.2 for s in ("seen", "unseen")),
                missing_ok=all(g[(c, "ctx", s, -1)] <= 0.1 for s in ("seen", "unseen"))) for c in ("mostly", "switch0", "switch1") if c in done]
verdict = pd.DataFrame(verdict).assign(kept=lambda d: d.fresh_ok & d.missing_ok)
verdict.to_csv(OUT / "verdict.csv", index=False)
print(verdict.to_string())
"""


def build(smoke):
    nb4 = nb04_cells()
    setup = es.SETUP.replace("SMOKE = False", "SMOKE = True") if smoke else es.SETUP
    setup = setup.replace('Path("../data/6_experiments/student")', 'Path("../data/6_experiments/twomodels")')
    region = swap(sp.REGION, "OUTPUTS = [(0, 1), (0, 2), (0, 3), (1, 1), (1, 2), (1, 3)]      # (pollutant, hours ahead) the cloud forecasts", eb.OUTPUTS9)
    old_arms = sp.MODEL[sp.MODEL.index("ARMS = {"):sp.MODEL.index("def build")]
    model = swap(sp.MODEL, old_arms, ARMS + "\n\n")
    cells = [md("# Experiment 12: two models on the box (fresh split model + ctx fallback) vs one mostly-fresh model"),
             code(setup), nb4[76], nb4[79], code(es.DATA), nb4[82], code(es.SIDE), nb4[85], nb4[86], nb4[87],
             code(region), code(sp.CLOUD), code(eb.AGED), code(model), code(RUN), code(SUMMARY)]
    return notebook([dict(c) for c in cells])
