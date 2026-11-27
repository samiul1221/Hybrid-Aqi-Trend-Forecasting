# V4-FINAL, stage 2 of 2 (GPU, data v2): ARCHITECTURE v4 measured in one run, trained in order cloud -> box.
#   cloud  the graph model of stage 1 (exp_v4cloud.py, out-of-fold) -> LightGBM stacked after it (out-of-fold, the
#          E11b winner) -> the regional broadcast (6 forecasts) + region-minus-own level gaps
#   box    GDC-CNN + ctx + node memory (E8 / E17; NO consensus filter: ABLATION), residual output (regional forecast +
#          local correction), trained with fake sensor faults (E13), on ALL 2.59 M training windows (E10: more data helps)
#   safety the box-alone model is the fallback (E12: broadcast not from the current hour; E19: node does not move with
#          the region), so the box-alone model is trained the same way (fault-augmented)
# Arms (3 seeds, same test windows as every experiment; seen = 27 training stations, unseen = 5 hold-out stations):
#   ctx        box alone, clean training (the reference used in every experiment)
#   ctx-aug    box alone, fault-augmented = the v4 FALLBACK model
#   v4-clean   the v4 network model, clean training (to report the cost of fault training)
#   v4         the v4 network model, fault-augmented = THE PROPOSED BOX MODEL
# Training data: train years 2018-2023 at the 27 training stations only; 2024 for early stopping; 2025-26 and the 5
# hold-out stations never seen in training (for the deployed product, retrain on all years AFTER the paper numbers).
# PRE-REGISTERED (written before the run):
#   headline  v4 vs ctx <= -3 % RMSE with the 95 % CI below 0 on seen AND unseen stations
#   fallback  ctx-aug within +0.5 % of ctx (fault training must not wreck the fallback on clean data)
# Saves the forecasts (val, seen, unseen; mean over seeds) for E15b / E19 / per-station tables (v4_preds.npz), and the
# seed-0 v4 and ctx-aug models as Keras + TFLite + C header for the ESP32 measurements.
from nb import nb04_cells, code, md, notebook
import exp_student as es
import exp_split as sp
import exp_memory as em
import exp_faults as ef
import exp_final2 as f2

GPU = True
DATASETS = ["samiulseikh/aqi-features"]
KERNELS = ["samiulseikh/aqi-exp-v4cloud"]

ALL_WINDOWS = """
# ALL training windows of the 27 training stations (2018-23), built in chunks so that the peak memory stays small
def make_big(w, build_one, size=400_000):
    parts = [build_one(w.iloc[i:i + size].reset_index(drop=True)) for i in range(0, len(w), size)]
    out = {}
    for key in parts[0]:
        out[key] = np.concatenate([p[key] for p in parts])
        for p in parts:                                   # free each chunk's copy as soon as it is merged
            p[key] = None
    return out

allw = pd.read_parquet(FEAT / "windows_A.parquet")
big_w = allw[(allw.split == "train") & ~allw.holdout].sample(frac=1, random_state=0).reset_index(drop=True)
if SMOKE:
    big_w = big_w.head(4000)
del allw
train = make_big(big_w, lambda w: normalise(make_set(w)))
gc.collect()
print("training set (all windows):", train["x"].shape, "| GPUs:", tf.config.list_physical_devices("GPU"), flush=True)
"""

AUG_ALL = """
# fault-augmented copy of ALL training windows (E13 recipe: 4 kinds on separate random 48 h episodes)
is_tr = SPLIT == "train"
aug_X = {}
for u in range(3):
    X = CLEAN_X[u]
    for k, kind in enumerate(("stuck", "drift", "spike", "dead")):
        act, st0 = episodes(48, is_tr, seed=100 + 10 * u + k, gap=4 * 14 * 24)
        X = corrupt(X, kind, act, st0, seed=k)
    aug_X[u] = X
set_network(aug_X)
train_aug = make_big(big_w, full_set)
train_aug["split_stack"], train_aug["rhat_stack"] = stack_features(train_aug)
set_network(CLEAN_X)
del aug_X
gc.collect()
print("augmented training set:", train_aug["x"].shape, flush=True)
"""

SAVE_CLOUD = """
# the trained cloud's output for every hour 2018 - Sep 2026 (out-of-fold in the training years), per unit:
# B = the broadcast regional forecast (LightGBM after the GNN), G = the GNN's own regional forecast,
# R = regional level of the boxes' sensors (ln PM2.5, ln PM10). Outputs: PM2.5 +1..+3 h, PM10 +1..+3 h (ln change)
np.savez_compressed(OUT / "cloud_regional_forecast.npz", ts=g0["ts"], split=SPLIT,
                    **{f"B{u}": STK[u] for u in range(3)}, **{f"G{u}": GREG[u] for u in range(3)},
                    **{f"R25_{u}": R25[u] for u in range(3)}, **{f"R10_{u}": R10[u] for u in range(3)})
print("saved the cloud: 6 LightGBM models + cloud_regional_forecast.npz", flush=True)
"""

ARMS = """ARMS = {"ctx": ([], False, "huber"), "ctx-aug": ([], False, "huber"),
        "v4-clean": (["split_stack", "mem"], True, "huber"), "v4": (["split_stack", "mem"], True, "huber")}
AUG_ARMS, EXPORT_ARMS = {"ctx-aug", "v4"}, {"ctx-aug", "v4"}"""

RUN = """
# the C array of a TFLite model, for the ESP32 sketch (same format as notebook 04)
def c_header(name, tflite_bytes, model):
    lines = [", ".join(f"0x{b:02x}" for b in tflite_bytes[i:i + 20]) for i in range(0, len(tflite_bytes), 20)]
    return "\\n".join([f"// architecture v4, model {name} (seed 0), made by exp_v4final.py. Do not edit: re-export instead.",
                       f"// inputs: {[t.name for t in model.inputs]}",
                       f"alignas(16) const unsigned char {name.replace('-', '_')}_model[] = {{", ",\\n".join(lines), "};",
                       f"const unsigned int {name.replace('-', '_')}_model_len = {len(tflite_bytes)};"]) + "\\n"

# memory: with 2.59 M windows (x2 for the fault-augmented copy) a plain model.fit(numpy) makes a full copy of the
# data inside TensorFlow for every training, and the 24 Nov run died of memory at seed 1. So the batches are cut from
# the arrays already in memory, one at a time, and Keras is cleared after every model.
class Batches(keras.utils.PyDataset):
    def __init__(self, xs, y, batch, shuffle, seed):
        super().__init__()
        self.xs, self.y, self.batch, self.shuffle = xs, y, batch, shuffle
        self.rng = np.random.default_rng(seed)
        self.order = self.rng.permutation(len(y)) if shuffle else np.arange(len(y))

    def __len__(self):
        return int(np.ceil(len(self.y) / self.batch))

    def __getitem__(self, i):
        k = np.sort(self.order[i * self.batch:(i + 1) * self.batch])
        return tuple(x[k] for x in self.xs), self.y[k]

    def on_epoch_end(self):
        if self.shuffle:
            self.rng.shuffle(self.order)

def train_arm(arm, seed):                                          # same as the shared one, fed by Batches
    model = build(arm, seed)
    model.compile(keras.optimizers.Adam(LR), loss=make_loss(ARMS[arm][2]), metrics=[rmse6])
    stop = keras.callbacks.EarlyStopping("val_rmse6", patience=PATIENCE, restore_best_weights=True, mode="min")
    yt = lambda s: np.concatenate([s["y"], s["w"]], 1).astype(np.float32)
    model.fit(Batches(inputs_of(arm, train), yt(train), BATCH, True, seed),
              validation_data=Batches(inputs_of(arm, val), yt(val), 4096, False, 0),
              epochs=EPOCHS, callbacks=[stop], verbose=2)
    return model

# train every arm x seed (fault-augmented arms on the augmented windows), keep val / test forecasts
rows, preds = [], {}
clean_train = train
for seed in SEEDS:
    for arm in ARMS:
        if time.time() - NOTEBOOK_START > 11 * 3600:
            continue
        start = time.time()
        train = train_aug if arm in AUG_ARMS else clean_train      # build / train_arm read the global `train`
        model = train_arm(arm, seed)
        for name, s in (("val", val), ("seen", test), ("unseen", unseen)):
            p = model.predict(inputs_of(arm, s), batch_size=4096, verbose=0)
            preds[(arm, seed, name)] = p
            if name != "val":
                rows.append(dict(arm=arm, seed=seed, stations=name, minutes=round((time.time() - start) / 60, 1),
                                 params=model.count_params(), **metrics(p, s)))
        print(rows[-2], flush=True)
        pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)
        if seed == SEEDS[0] and arm in EXPORT_ARMS:                # the models for the ESP32
            model.save(OUT / f"{arm}.keras")
            tflite_bytes = tf.lite.TFLiteConverter.from_keras_model(model).convert()
            (OUT / f"{arm}.tflite").write_bytes(tflite_bytes)
            (OUT / f"{arm.replace('-', '_')}_model.h").write_text(c_header(arm, tflite_bytes, model))
            print(f"exported {arm}: {len(tflite_bytes) / 1024:.1f} KB, {model.count_params()} parameters", flush=True)
        del model
        keras.backend.clear_session()                              # free what TensorFlow kept from this model
        gc.collect()
train = clean_train
"""

PAIRS = """PAIRS = [("v4", "ctx"), ("v4", "ctx-aug"), ("v4", "v4-clean"), ("ctx-aug", "ctx"), ("v4-clean", "ctx")]"""

VERDICT = """
# the pre-registered checks, and the forecasts for the laptop analyses
g = tests.set_index(["A", "B", "stations"])
checks = [dict(check="headline: v4 vs ctx <= -3 %, CI < 0, seen and unseen",
               passed=bool(all(g.loc[("v4", "ctx", s), "rmse_change_pct"] <= -3 and g.loc[("v4", "ctx", s), "ci_high"] < 0 for s in ("seen", "unseen")))),
          dict(check="fallback: ctx-aug within +0.5 % of ctx, seen and unseen",
               passed=bool(all(g.loc[("ctx-aug", "ctx", s), "rmse_change_pct"] <= 0.5 for s in ("seen", "unseen"))))]
print(pd.DataFrame(checks).to_string())
pd.DataFrame(checks).to_csv(OUT / "verdict.csv", index=False)

save = {}
for name, s in (("val", val), ("seen", test), ("unseen", unseen)):
    save[f"{name}_y"], save[f"{name}_row"], save[f"{name}_station"], save[f"{name}_unit"] = s["y"], s["row"], s["station"], s["unit"]
    save[f"{name}_base"], save[f"{name}_rhat_stack"] = s["base"], s["rhat_stack"]
    for arm in ARMS:
        ps = [preds[k] for k in preds if k[0] == arm and k[2] == name]
        if ps:
            save[f"{name}_{arm}"] = np.mean(ps, axis=0).astype(np.float32)
np.savez_compressed(OUT / "v4_preds.npz", **save)
print("saved forecasts:", len(save), "arrays; total minutes:", round((time.time() - NOTEBOOK_START) / 60))
"""


def swap(text, old, new):
    assert text.count(old) == 1, old[:60]
    return text.replace(old, new)


def build(smoke):
    nb4 = nb04_cells()
    setup = es.SETUP.replace("SMOKE = False", "SMOKE = True") if smoke else es.SETUP
    setup = setup.replace('Path("../data/6_experiments/student")', 'Path("../data/6_experiments/v4final")')
    old_arms = sp.MODEL[sp.MODEL.index("ARMS = {"):sp.MODEL.index("def build")]
    model = swap(sp.MODEL, old_arms, ARMS + "\n\n")
    model = swap(model, '([s["rhat"]] if residual else [])', '([s["rhat_stack"] if "split_stack" in sides else s["rhat"]] if residual else [])')
    metrics = sp.RUN[:sp.RUN.index("rows, preds = [], {}")]
    # keep the trained cloud: the 6 final LightGBM models (trained on all training years = what a server would run)
    stack = swap(f2.STACK, "    m = fit_stack(np.flatnonzero(is_train))\n",
                 "    m = fit_stack(np.flatnonzero(is_train))\n"
                 "    m.save_model(str(OUT / f\"cloud_lightgbm_output{j}.txt\"))       # output j: PM2.5 / PM10 x +1..+3 h\n")
    cells_cloud = [code(stack), code(SAVE_CLOUD)]
    cells = [md("# V4-FINAL: architecture v4 in one run (cloud graph model -> LightGBM after it -> box model with memory)"),
             code(setup), nb4[76], nb4[79], code(es.DATA), nb4[82], code(es.SIDE), code(ALL_WINDOWS),
             nb4[85], nb4[86], nb4[87], code(sp.REGION), code(sp.CLOUD), code(sp.DENOISE), code(em.MEMORY),
             *cells_cloud, code(ef.FAULTS), code(AUG_ALL), code(model), code(metrics + RUN),
             code(PAIRS + em.SUMMARY), code(VERDICT)]
    return notebook([dict(c) for c in cells])
