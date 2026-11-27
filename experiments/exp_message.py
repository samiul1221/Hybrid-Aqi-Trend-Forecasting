# Idea 21 (CPU, data v2): a LEARNED BROADCAST MESSAGE (task-oriented communication).
# Today the cloud sends hand-picked numbers: 6 regional forecasts (LightGBM after the GNN) + 2 regional levels R. Here a
# small cloud-side ENCODER (part of the model, run in the cloud) turns everything the cloud knows that hour into 6
# bytes, trained TOGETHER with the box model so that the bytes are the ones that help the box most. The bytes are real
# bytes: tanh output rounded to 1 / 127 steps in the forward pass (straight-through gradient in training).
# The 2 regional levels stay in every arm (node memory and the level gaps need them), so every arm sends 8 bytes except
# hand6+learned6 (14 bytes).
#   cloud features of an hour (per unit): the regional table of the CLOUD cell (regional sensor means, lags, changes,
#   ERA5 now, clock), the GNN's 6 regional forecasts and the stacked LightGBM's 6 forecasts, standardised
# Arms (box = v4's: memory, residual output where a forecast exists; 200 k windows, 3 seeds):
#   hand6           6 hand-picked forecasts + gaps + memory, residual on the forecast              (= v4, 8 bytes)
#   learned6        6 learned bytes + gaps + memory (no forecast in the message: plain output)     (8 bytes)
#   hand6+learned6  v4 + 6 extra learned bytes                                                     (14 bytes)
#   learned6-placebo  learned6 with the cloud features of one WEEK EARLIER (same encoder, wrong hour)
# PRE-REGISTERED RULE (written before the run): the learned message is kept if learned6 beats hand6 (same 8 bytes) by
#   <= -0.3 % RMSE with the 95 % CI below 0 on seen AND unseen stations and beats its placebo; or, as an extension, if
#   hand6+learned6 beats hand6 by <= -0.3 % with CI < 0 on both and beats the placebo.
from nb import nb04_cells, code, md, notebook
import exp_student as es
import exp_split as sp
import exp_memory as em
import exp_final2 as f2

GPU = False
DATASETS = ["samiulseikh/aqi-features"]
KERNELS = ["samiulseikh/aqi-exp-gnnreg"]

CLOUDFEAT = """
# every window's cloud feature vector (the hour's regional table + GNN + stacked forecasts), and the week-old placebo
CF = {u: pd.concat([TABS[u], pd.DataFrame(STK[u], columns=[f"s{j}" for j in range(6)])], axis=1).to_numpy(np.float32) for u in range(3)}
mu = np.nanmean(np.concatenate([CF[u][is_train] for u in range(3)]), 0)
sd = np.nanstd(np.concatenate([CF[u][is_train] for u in range(3)]), 0) + 1e-6          # training statistics
for u in range(3):
    CF[u] = np.nan_to_num((CF[u] - mu) / sd).astype(np.float32)
CFX = {u: np.roll(CF[u], 168, axis=0) for u in range(3)}                                   # one week earlier

def cloud_features(s, table):
    f = np.zeros((len(s["row"]), CF[0].shape[1]), np.float32)
    for u in range(3):
        k = s["unit"] == u
        f[k] = table[u][s["row"][k]]
    return f
for s in (train, val, test, unseen):
    s["cloud"], s["cloudX"] = cloud_features(s, CF), cloud_features(s, CFX)
    s["gaps"] = s["split_stack"][:, 6:]                         # region minus own level (from the 2 level bytes)
print("cloud features per hour:", train["cloud"].shape[1], flush=True)
"""

MODEL = """
# v4's box model; a side input named "cloud*" goes through the cloud-side ENCODER first (6 bytes on the air)
ARMS = {"hand6": (["split_stack", "mem"], "rhat_stack"), "learned6": (["cloud", "gaps", "mem"], None),
        "hand6+learned6": (["split_stack", "cloud", "mem"], "rhat_stack"), "learned6-placebo": (["cloudX", "gaps", "mem"], None)}

def to_bytes(v):                                                  # tanh in [-1, 1] -> 255 levels; straight-through
    q = keras.ops.round(v * 127.0) / 127.0
    return v + keras.ops.stop_gradient(q - v)

def build(arm, seed):
    sides, residual = ARMS[arm]
    keras.utils.set_random_seed(seed)
    x_in, s_in, c_in = keras.Input((12, train["x"].shape[2])), keras.Input((6,)), keras.Input((train["ctx"].shape[1],))
    x = PositionCode()(layers.Dense(D)(x_in))
    for dilation in (1, 2, 4):
        x = gdc_block(x, D, dilation)
    parts, inputs = [layers.Flatten()(x), layers.Dense(D, activation="gelu")(c_in)], [x_in, s_in, c_in]
    for name in sides:
        z = keras.Input((train[name].shape[1],))
        h = z
        if name.startswith("cloud"):                              # the cloud-side encoder -> 6 bytes -> the box
            h = layers.Dense(32, activation="gelu", name="cloud_encoder_1")(z)
            h = layers.Lambda(to_bytes, name="message_6_bytes")(layers.Dense(6, activation="tanh", name="cloud_encoder_2")(h))
        parts.append(layers.Dense(D, activation="gelu")(h))
        inputs.append(z)
    y = layers.Dense(6)(layers.Concatenate()(parts)) * s_in
    if residual:
        r_in = keras.Input((6,))
        inputs.append(r_in)
        y = y + r_in
    return keras.Model(inputs, y)

def inputs_of(arm, s):
    sides, residual = ARMS[arm]
    return [s["x"], s["scale"], s["ctx"]] + [s[n] for n in sides] + ([s[residual]] if residual else [])

def huber_loss(yt, yp):
    d = keras.ops.abs(yp - yt[:, :6])
    return keras.ops.mean(keras.ops.where(d <= 1.0, 0.5 * d * d, d - 0.5))

def rmse6(yt, yp):
    return keras.ops.sqrt(keras.ops.mean((yp - yt[:, :6]) ** 2))

def train_arm(arm, seed):
    model = build(arm, seed)
    model.compile(keras.optimizers.Adam(LR), loss=huber_loss, metrics=[rmse6])
    stop = keras.callbacks.EarlyStopping("val_rmse6", patience=PATIENCE, restore_best_weights=True, mode="min")
    yt = lambda s: np.concatenate([s["y"], s["w"]], 1)
    model.fit(inputs_of(arm, train), yt(train), validation_data=(inputs_of(arm, val), yt(val)),
              batch_size=BATCH, epochs=EPOCHS, callbacks=[stop], verbose=2)
    return model
"""

PAIRS = """PAIRS = [("learned6", "hand6"), ("learned6", "learned6-placebo"), ("hand6+learned6", "hand6"), ("hand6+learned6", "learned6-placebo")]"""

VERDICT = """
# the pre-registered rule
g = tests.set_index(["A", "B", "stations"])
def below(a, b, limit=None):
    return all((a, b, s) in g.index and g.loc[(a, b, s), "ci_high"] < 0 and (limit is None or g.loc[(a, b, s), "rmse_change_pct"] <= limit)
               for s in ("seen", "unseen"))
same_budget = bool(below("learned6", "hand6", -0.3) and below("learned6", "learned6-placebo"))
extension = bool(below("hand6+learned6", "hand6", -0.3) and below("hand6+learned6", "learned6-placebo"))
print("VERDICT: learned message", "KEPT (same 8 bytes)" if same_budget else "", "KEPT (+6 bytes)" if extension else "",
      "" if (same_budget or extension) else "fails")
pd.DataFrame([dict(rule="learned6 vs hand6 (8 B) or hand6+learned6 vs hand6 (14 B): <= -0.3 %, CI < 0, and vs placebo, seen and unseen",
                   same_budget_passed=same_budget, extension_passed=extension)]).to_csv(OUT / "verdict.csv", index=False)
"""


def build(smoke):
    nb4 = nb04_cells()
    setup = es.SETUP.replace("SMOKE = False", "SMOKE = True") if smoke else es.SETUP
    setup = setup.replace('Path("../data/6_experiments/student")', 'Path("../data/6_experiments/message")')
    run = sp.RUN.replace("split_results.csv", "results.csv")
    cells = [md("# Idea 21: a learned 6-byte broadcast message (cloud encoder + box trained together)"),
             code(setup), nb4[76], nb4[79], code(es.DATA), nb4[82], code(es.SIDE), nb4[85], nb4[86], nb4[87],
             code(sp.REGION), code(sp.CLOUD), code(sp.DENOISE), code(em.MEMORY), code(f2.STACK), code(CLOUDFEAT),
             code(MODEL), code(run), code(PAIRS + em.SUMMARY), code(VERDICT)]
    return notebook([dict(c) for c in cells])
