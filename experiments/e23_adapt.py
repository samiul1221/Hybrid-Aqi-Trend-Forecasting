# Idea 23 (laptop, no training): ON-DEVICE ADAPTATION. A deployed box keeps correcting itself from its OWN sensor:
# h hours after a forecast it sees how its own sensor ln PM actually changed, so it knows its own error (sensor change
# minus forecast). It keeps an EWMA of these errors (only errors already in the past: verification hour < now) and
# adds lam x that bias to every new forecast. No reference instrument, no retraining, ~12 numbers on the ESP32.
#   bias_i(t)  = EWMA over past forecasts f of node i with t_f + h < t of [ (S(t_f + h) - S(t_f)) - forecast_f,h ]
#   adapted    = forecast + lam * bias          lam fitted on the 2024 validation windows (grid 0, 0.1, ..., 1)
# Placebo: the bias of ANOTHER node. Forecasts: the proposed model of FINAL (final2/final_preds.npz, mean of 3 seeds).
# PRE-REGISTERED (written before running): kept if adapted beats the model by <= -0.3 % RMSE (vs the TRUE change) with
# the 95 % CI below 0 on seen AND unseen stations, and beats the placebo.
#   uv run python experiments/e23_adapt.py
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/6_experiments/final2"
MODEL = "mem-stack-aug"
z = np.load(OUT / "final_preds.npz")
H = [1, 2, 3, 1, 2, 3]                                       # hours ahead of the 6 outputs
POL = [0, 0, 0, 1, 1, 1]                                     # 0 = PM2.5, 1 = PM10

# the box's own sensor ln PM (measured hours only), per unit: [hour, station, 2]
SENS = {}
for u in range(3):
    X = np.load(ROOT / f"data/4_features/grid_u{u}.npz")["X"]
    m = X[:, :, 22] > 0
    SENS[u] = np.stack([np.where(m, X[:, :, 0], np.nan), np.where(m, X[:, :, 1], np.nan)], axis=-1)


def own_errors(name):
    # per window: (own sensor change - forecast) for each output, and the hour it becomes known
    row, st, un, p = z[f"{name}_row"], z[f"{name}_station"], z[f"{name}_unit"], z[f"{name}_{MODEL}"]
    err = np.full(p.shape, np.nan)
    for u in range(3):
        k = un == u
        for j in range(6):
            s = SENS[u][:, :, POL[j]]
            err[k, j] = (s[row[k] + H[j], st[k]] - s[row[k], st[k]]) - p[k, j]
    return err


def bias(name, swap=False, halflife=20):
    # EWMA of a node's own past errors, as known at each window's forecast hour (strictly past verification only)
    row, st, un = z[f"{name}_row"], z[f"{name}_station"], z[f"{name}_unit"]
    err = own_errors(name)
    df = pd.DataFrame({"row": row, "st": st, "un": un, "i": np.arange(len(row))})
    out = np.zeros(err.shape)
    nodes = sorted(set(zip(un, st)))
    partner = {node: nodes[(k + 7) % len(nodes)] for k, node in enumerate(nodes)}   # placebo: another node's errors
    for (u, s), grp in df.groupby(["un", "st"]):
        src_u, src_s = partner[(u, s)] if swap else (u, s)
        src = df[(df.un == src_u) & (df.st == src_s)]
        for j in range(6):
            e = pd.DataFrame({"known": src.row.to_numpy() + H[j] + 1, "e": err[src.i.to_numpy(), j]}).dropna().sort_values("known")
            if e.empty:
                continue
            e["b"] = e.e.ewm(halflife=halflife).mean()
            q = pd.DataFrame({"row": grp.row.to_numpy(), "i": grp.i.to_numpy()}).sort_values("row")
            m = pd.merge_asof(q, e[["known", "b"]], left_on="row", right_on="known", direction="backward")   # known <= row
            out[m.i.to_numpy(), j] = np.nan_to_num(m.b.to_numpy())
    return out


def rmse(p, y):
    return float(np.sqrt(np.mean((p - y) ** 2)))


def boot(pa, pb, y, row, n=4000):
    week = (row - row.min()) // 168
    sa, sb = np.bincount(week, ((pa - y) ** 2).sum(1)), np.bincount(week, ((pb - y) ** 2).sum(1))
    sa, sb = sa[sb > 0], sb[sb > 0]
    idx = np.random.default_rng(0).integers(0, len(sa), (n, len(sa)))
    d = 100 * (np.sqrt(sa[idx].sum(1) / sb[idx].sum(1)) - 1)
    return round(100 * (np.sqrt(sa.sum() / sb.sum()) - 1), 3), round(np.percentile(d, 2.5), 3), round(np.percentile(d, 97.5), 3)


def main():
    bv = bias("val")
    lams = np.round(np.arange(0, 1.01, 0.1), 1)
    lam = lams[np.argmin([rmse(z[f"val_{MODEL}"] + l * bv, z["val_y"]) for l in lams])]
    print("lam fitted on 2024:", lam)
    rows = []
    for name in ("seen", "unseen"):
        y, row, p = z[f"{name}_y"], z[f"{name}_row"], z[f"{name}_{MODEL}"]
        a, x = p + lam * bias(name), p + lam * bias(name, swap=True)
        for label, q in (("adapted", a), ("placebo", x)):
            c, lo, hi = boot(q, p, y, row)
            rows.append(dict(stations=name, arm=label, rmse_change_vs_model_pct=c, ci_low=lo, ci_high=hi))
        c, lo, hi = boot(a, x, y, row)
        rows.append(dict(stations=name, arm="adapted vs placebo", rmse_change_vs_model_pct=c, ci_low=lo, ci_high=hi))
    res = pd.DataFrame(rows)
    g = res.set_index(["arm", "stations"])
    kept = all(g.loc[("adapted", s), "rmse_change_vs_model_pct"] <= -0.3 and g.loc[("adapted", s), "ci_high"] < 0 and
               g.loc[("adapted vs placebo", s), "ci_high"] < 0 for s in ("seen", "unseen"))
    res.to_csv(OUT / "e23_adapt.csv", index=False)
    print(res.to_string(index=False))
    print("VERDICT:", "on-device adaptation KEPT" if kept else "on-device adaptation fails", f"(lam = {lam})")


if __name__ == "__main__":
    main()
