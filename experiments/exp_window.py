# Idea 26 (CPU, data v2): LONGER BOX WINDOW + a HELPER TASK (= idea 17).
#   48 h window   the box model sees the last 48 h instead of 24 h (still 12 patches, now 4 h each, so the model size
#                 barely changes); daily cycles of the day before become visible
#   helper task   during training the box also predicts its OWN next-hour change of humidity and temperature (labels from
#                 its own sensors: no reference needed); loss = main Huber + 0.2 x helper Huber. Only the 6 PM outputs
#                 are deployed / scored. Idea (Wang et al. 2024): predicting the weather alongside helps the main task.
# Arms (memory + LightGBM broadcast with residual output, as v4's box; 200 k windows, 3 seeds; windows with at least
# 48 h of history only, the same windows for every arm):
#   w24 (today), w48, w24+aux, w48+aux
# PRE-REGISTERED RULE (written before the run): a variant is kept if it beats w24 by <= -0.3 % RMSE with the 95 % CI
#   below 0 on seen AND unseen stations.
from nb import nb04_cells, code, md, notebook
import exp_student as es
import exp_split as sp
import exp_memory as em

GPU = False
DATASETS = ["samiulseikh/aqi-features"]

WINDOW = """
# same windows for every arm: at least 48 h of history; then the 48 h inputs and the helper-task labels
def subset(s, keep):
    for key, value in list(s.items()):
        if hasattr(value, "shape") and len(value) == len(keep):
            s[key] = value[keep]
for s in (train, val, test, unseen):
    subset(s, s["row"] >= 47)

def window_x(s, lookback):
    x = np.zeros((len(s["row"]), lookback, len(USED)), np.float32)
    for u in range(3):
        k = s["unit"] == u
        hours = s["row"][k][:, None] + np.arange(-lookback + 1, 1)[None]
        x[k] = grids[u]["X"][hours, s["station"][k][:, None]][:, :, [FEATURES.index(f) for f in USED]]
    # the extra 24 h before a 24 h window can have sensor gaps (the 24 h part never has): fill a gap with the
    # window's own mean of that feature (what the box would do), 0 if the feature is missing all window
    mean = np.nanmean(x, axis=1, keepdims=True)
    x = np.where(np.isnan(x), np.nan_to_num(mean), x)
    return preprocess(x)                                         # 12 patches (4 h each for 48 h), target scale

def helper_labels(s):                                            # own next-hour change of RH (/5 %) and T (/1 C)
    a = np.zeros((len(s["row"]), 2), np.float32)
    for u in range(3):
        k = s["unit"] == u
        X, r, i = grids[u]["X"], s["row"][k], s["station"][k]
        for c, (f, unit) in enumerate((("rh", 5.0), ("t", 1.0))):
            j = FEATURES.index(f)
            a[k, c] = (X[r + 1, i, j] - X[r, i, j]) / unit
    return np.nan_to_num(a)

for s in (train, val, test, unseen):
    s["x48"], s["scale48"] = window_x(s, 48)
    s["aux"] = helper_labels(s)
assert all(np.isfinite(s["x48"]).all() and np.isfinite(s["scale48"]).all() for s in (train, val, test, unseen)), "NaN in the 48 h inputs"
print("windows (>= 48 h history):", {n: len(s["row"]) for n, s in (("train", train), ("val", val), ("test", test), ("unseen", unseen))},
      "| x48:", train["x48"].shape, flush=True)
"""

MODEL = """
# the box model of v4 (memory + broadcast, residual output), with a 24 or 48 h window and an optional helper head
ARMS = {"w24": (24, False), "w48": (48, False), "w24+aux": (24, True), "w48+aux": (48, True)}
SIDES = ["split", "mem"]

def build(arm, seed):
    lookback, aux = ARMS[arm]
    keras.utils.set_random_seed(seed)
    xkey = "x" if lookback == 24 else "x48"
    x_in, s_in, c_in = keras.Input((12, train[xkey].shape[2])), keras.Input((6,)), keras.Input((train["ctx"].shape[1],))
    x = PositionCode()(layers.Dense(D)(x_in))
    for dilation in (1, 2, 4):
        x = gdc_block(x, D, dilation)
    parts, inputs = [layers.Flatten()(x), layers.Dense(D, activation="gelu")(c_in)], [x_in, s_in, c_in]
    for name in SIDES:
        z = keras.Input((train[name].shape[1],))
        parts.append(layers.Dense(D, activation="gelu")(z))
        inputs.append(z)
    r_in = keras.Input((6,))
    inputs.append(r_in)
    h = layers.Concatenate()(parts)
    y = layers.Dense(6)(h) * s_in + r_in                          # regional forecast + local correction
    infer = keras.Model(inputs, y)                                 # what is deployed and scored
    train_out = layers.Concatenate()([y, layers.Dense(2)(h)]) if aux else y
    return keras.Model(inputs, train_out), infer

def inputs_of(arm, s):
    lookback, _ = ARMS[arm]
    return [s["x"] if lookback == 24 else s["x48"], s["scale"] if lookback == 24 else s["scale48"], s["ctx"]] + [s[n] for n in SIDES] + [s["rhat"]]

def huber(d):
    d = keras.ops.abs(d)
    return keras.ops.where(d <= 1.0, 0.5 * d * d, d - 0.5)

def make_loss(aux):
    def loss(yt, yp):                                            # y_true = [y (6), helper labels (2)]
        out = keras.ops.mean(huber(yp[:, :6] - yt[:, :6]))
        if aux:
            out = out + 0.2 * keras.ops.mean(huber(yp[:, 6:] - yt[:, 6:]))
        return out
    return loss

def rmse6(yt, yp):
    return keras.ops.sqrt(keras.ops.mean((yp[:, :6] - yt[:, :6]) ** 2))

def train_arm(arm, seed):
    model, infer = build(arm, seed)
    model.compile(keras.optimizers.Adam(LR), loss=make_loss(ARMS[arm][1]), metrics=[rmse6])
    stop = keras.callbacks.EarlyStopping("val_rmse6", patience=PATIENCE, restore_best_weights=True, mode="min")
    yt = lambda s: np.concatenate([s["y"], s["aux"]], 1)
    model.fit(inputs_of(arm, train), yt(train), validation_data=(inputs_of(arm, val), yt(val)),
              batch_size=BATCH, epochs=EPOCHS, callbacks=[stop], verbose=2)
    return infer                                                   # shares the trained layers
"""

PAIRS = """PAIRS = [("w48", "w24"), ("w24+aux", "w24"), ("w48+aux", "w24"), ("w48+aux", "w48")]"""

VERDICT = """
# the pre-registered rule
g = tests.set_index(["A", "B", "stations"])
kept = [a for a in ("w48", "w24+aux", "w48+aux")
        if all((a, "w24", s) in g.index and g.loc[(a, "w24", s), "rmse_change_pct"] <= -0.3 and g.loc[(a, "w24", s), "ci_high"] < 0 for s in ("seen", "unseen"))]
print("VERDICT:", f"kept: {kept}" if kept else "no variant beats the 24 h window")
pd.DataFrame([dict(rule="variant vs w24 <= -0.3 %, CI < 0, seen and unseen", kept=" ".join(kept), passed=bool(kept))]).to_csv(OUT / "verdict.csv", index=False)
"""


def build(smoke):
    nb4 = nb04_cells()
    setup = es.SETUP.replace("SMOKE = False", "SMOKE = True") if smoke else es.SETUP
    setup = setup.replace('Path("../data/6_experiments/student")', 'Path("../data/6_experiments/window")')
    run = sp.RUN.replace("split_results.csv", "results.csv")
    cells = [md("# Idea 26: 48 h box window and a helper task (own next-hour humidity / temperature)"),
             code(setup), nb4[76], nb4[79], code(es.DATA), nb4[82], code(es.SIDE), nb4[85], nb4[86], nb4[87],
             code(sp.REGION), code(sp.CLOUD), code(sp.DENOISE), code(em.MEMORY), code(WINDOW), code(MODEL), code(run),
             code(PAIRS + em.SUMMARY), code(VERDICT)]
    return notebook([dict(c) for c in cells])
