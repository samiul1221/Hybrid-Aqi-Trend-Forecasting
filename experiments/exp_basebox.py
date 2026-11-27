# Baselines, phase 1 (GPU, data v2): SINGLE-BOX forecasters from the literature, on the SAME data as V5-FINAL.
# Every model gets exactly what our box-alone model gets: its own 24 h window of the 23 simulated sensor features
# (instance-normalised, as on the ESP32), the target scale and the current-hour context; the same target (change of
# ln PM, +1..+3 h, PM2.5 and PM10), the same ALL 2.59 M training windows, 2024 for early stopping, 3 seeds, and the same
# test windows as V5-FINAL (scored against v5 afterwards with experiments/compare_baselines.py).
# Models (our re-implementations following each paper's description; the papers are cited in docs/BASELINES.md):
#   persistence  no change (the "skill" reference)
#   lightgbm     gradient boosting on window summaries (last value, 3 / 6 / 24 h means, 24 h slope per feature) + ctx
#   lstm, gru    one recurrent layer (64 units) over the 24 hours + ctx
#   dlinear      DLinear (Zeng et al. 2023): moving-average trend / remainder split, one linear map each
#   patchtst     PatchTST (Nie et al. 2023): channel-independent 4 h patches, 2 Transformer encoder layers
#   tsmnet       TSMNet-lite (Tang & Guan 2025): the 24 h series folded into a 2-D map (2 x 12 h) per feature,
#                dilated 2-D convolutions, MLP head (lite: our reading of the paper, no official code)
# The box-alone GDC-CNN (ctx) and v5 come from V5-FINAL (same windows).
from nb import nb04_cells, code, md, notebook
import exp_student as es
import exp_split as sp
import exp_v4final as v4

GPU = True
DATASETS = ["samiulseikh/aqi-features"]

MODELS = """
# the single-box baselines: same inputs as the box-alone model (window patches, target scale, ctx)
NF = len(USED)                                                    # 23 features per hour

def sequence(x_in):                                               # 12 patches of 2 h -> the 24 h x 23 series
    return layers.Reshape((24, NF))(x_in)

def head(h, c_in, s_in):                                          # same output as our box model: 6 changes x scale
    h = layers.Concatenate()([h, layers.Dense(32, activation="gelu")(c_in)])
    return layers.Dense(6)(layers.Dense(64, activation="gelu")(h)) * s_in

def transformer_block(z, d, heads=4):
    a = layers.MultiHeadAttention(heads, d // heads)(z, z)
    z = layers.LayerNormalization()(z + a)
    f = layers.Dense(d)(layers.Dense(2 * d, activation="gelu")(z))
    return layers.LayerNormalization()(z + f)

def build(arm, seed):
    keras.utils.set_random_seed(seed)
    x_in, s_in, c_in = keras.Input((12, train["x"].shape[2])), keras.Input((6,)), keras.Input((train["ctx"].shape[1],))
    x = sequence(x_in)                                            # [batch, 24, 23]
    if arm in ("lstm", "gru"):
        rnn = layers.LSTM if arm == "lstm" else layers.GRU
        h = rnn(64)(x)
    elif arm == "dlinear":                                        # trend = 5 h moving average, remainder = x - trend
        trend = layers.AveragePooling1D(5, strides=1, padding="same")(x)
        rest = layers.Subtract()([x, trend])
        h = layers.Concatenate()([layers.Flatten()(layers.Dense(1)(layers.Permute((2, 1))(trend))),
                                  layers.Flatten()(layers.Dense(1)(layers.Permute((2, 1))(rest))), c_in])   # one linear map per feature (+ ctx, linear)
        return keras.Model([x_in, s_in, c_in], layers.Dense(6)(h) * s_in)                            # DLinear is linear
    elif arm == "patchtst":                                       # each feature alone: 6 patches of 4 h -> Transformer
        z = layers.Reshape((NF, 6, 4))(layers.Permute((2, 1))(x))      # [batch, feature, patch, 4 h]
        z = layers.Dense(32)(z)                                         # patch embedding
        z = layers.Lambda(lambda t: keras.ops.reshape(t, (-1, 6, 32)))(z)   # every feature its own sequence
        z = PositionCode()(z)                                           # learned position of the 6 patches
        for _ in range(2):
            z = transformer_block(z, 32)
        z = layers.Lambda(lambda t: keras.ops.reshape(t, (-1, NF * 6 * 32)))(z)
        h = layers.Dense(128, activation="gelu")(z)
    elif arm == "tsmnet":                                         # fold 24 h into a 2 x 12 map per feature, 2-D dilated convs
        z = layers.Reshape((2, 12, NF))(x)
        for rate in (1, 2, 4):
            z = layers.Conv2D(32, (2, 3), padding="same", dilation_rate=(1, rate), activation="gelu")(z)
        h = layers.Flatten()(z)
    return keras.Model([x_in, s_in, c_in], head(h, c_in, s_in))

def inputs_of(arm, s):
    return [s["x"], s["scale"], s["ctx"]]

def make_loss(kind):
    def loss(yt, yp):
        d = keras.ops.abs(yp - yt[:, :6])
        return keras.ops.mean(keras.ops.where(d <= 1.0, 0.5 * d * d, d - 0.5))
    return loss

def rmse6(yt, yp):
    return keras.ops.sqrt(keras.ops.mean((yp - yt[:, :6]) ** 2))

ARMS = {"lstm": None, "gru": None, "dlinear": None, "patchtst": None, "tsmnet": None}
ARMS = {a: ([], None, "huber") for a in ARMS}                     # (the shared RUN cell reads ARMS[arm][2])
AUG_ARMS, EXPORT_ARMS = set(), set()
train_aug = None
"""

LIGHTGBM = """
# LightGBM on window summaries (one model per output), + persistence
import lightgbm as lgb
def summaries(s):
    x = s["x"].reshape(len(s["x"]), 24, NF)
    slope = x[:, -1] - x[:, 0]
    return np.concatenate([x[:, -1], x[:, -3:].mean(1), x[:, -6:].mean(1), x.mean(1), slope, s["ctx"]], axis=1).astype(np.float32)
lgb_preds = {}
start = time.time()
Xtr, Xva = summaries(train), summaries(val)
for name, s in (("seen", test), ("unseen", unseen)):
    lgb_preds[name] = np.zeros_like(s["y"])
Xte = {"seen": summaries(test), "unseen": summaries(unseen)}
for j in range(6):
    params = dict(objective="huber", alpha=1.0, learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=4)
    target = train["y"][:, j] / train["scale"][:, j]                # same scaled target as the neural models
    m = lgb.train(params, lgb.Dataset(Xtr, target), 2000 if not SMOKE else 10,
                  valid_sets=[lgb.Dataset(Xva, val["y"][:, j] / val["scale"][:, j])],
                  callbacks=[lgb.early_stopping(50, verbose=False)])
    for name, s in (("seen", test), ("unseen", unseen)):
        lgb_preds[name][:, j] = m.predict(Xte[name]) * s["scale"][:, j]
    print("lightgbm output", j, "trees", m.best_iteration, f"{(time.time() - start) / 60:.0f} min", flush=True)
del Xtr, Xva
gc.collect()
"""

SAVE = """
# results of the neural baselines (3 seeds) + LightGBM + persistence, and every forecast (mean over seeds) for the comparison
res = pd.DataFrame(rows)
for name, s in (("seen", test), ("unseen", unseen)):
    for seed in SEEDS:
        preds[("lightgbm", seed, name)] = lgb_preds[name]
        preds[("persistence", seed, name)] = np.zeros_like(s["y"])
    rows.append(dict(arm="lightgbm", seed=0, stations=name, **metrics(lgb_preds[name], s)))
    rows.append(dict(arm="persistence", seed=0, stations=name, **metrics(np.zeros_like(s["y"]), s)))
res = pd.DataFrame(rows)
res.to_csv(OUT / "results.csv", index=False)
print(res.groupby(["stations", "arm"]).skill.agg(["mean", "std"]).round(2).unstack("stations").to_string())
save = {}
for name, s in (("seen", test), ("unseen", unseen)):
    save[f"{name}_y"], save[f"{name}_row"], save[f"{name}_station"], save[f"{name}_unit"] = s["y"], s["row"], s["station"], s["unit"]
    save[f"{name}_base"] = s["base"]
    for arm in {k[0] for k in preds}:
        ps = [preds[k] for k in preds if k[0] == arm and k[2] == name]
        save[f"{name}_{arm}"] = np.mean(ps, axis=0).astype(np.float32)
np.savez_compressed(OUT / "baseline_preds.npz", **save)
print("saved:", sorted({k[0] for k in preds}), "| total minutes:", round((time.time() - NOTEBOOK_START) / 60))
"""


def build(smoke):
    nb4 = nb04_cells()
    setup = es.SETUP.replace("SMOKE = False", "SMOKE = True") if smoke else es.SETUP
    setup = setup.replace('Path("../data/6_experiments/student")', 'Path("../data/6_experiments/basebox")')
    metrics = sp.RUN[:sp.RUN.index("rows, preds = [], {}")]
    run = v4.RUN.replace('train = train_aug if arm in AUG_ARMS else clean_train', 'train = clean_train')
    cells = [md("# Baselines phase 1: single-box forecasters from the literature on the same data as V5-FINAL"),
             code(setup), nb4[76], nb4[79], code(es.DATA), nb4[82], code(es.SIDE), code(v4.ALL_WINDOWS),
             nb4[85], code(sp.REGION), code(sp.DENOISE.replace("for s in (train, val, test, unseen):\n    s.update(net_features(s))\n", "for s in (train, val, test, unseen):\n")),
             code(MODELS), code(metrics + run), code(LIGHTGBM), code(SAVE)]
    return notebook([dict(c) for c in cells])
