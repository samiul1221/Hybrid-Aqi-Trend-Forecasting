# Experiment 19 (laptop, no training): a per-node SAFEGUARD for the network design.
# E15b: the proposed model is better at 25 / 27 seen and 5 / 5 unseen stations, but 49 % WORSE at Sector 30 Faridabad,
# whose PM stopped following the city in the test years (already the weakest link in 2024). A network model is only
# safe at nodes that move with the region. Two rules, both decided on 2024 (validation) data only:
#   rule A  "validation check": a station keeps the proposed model only if it beat the box-alone model (ctx) on its
#           own 2024 validation windows (needs true PM at the node: a co-location period). Seen stations only (the
#           unseen stations have no validation windows: they keep the model).
#   rule B  "no-truth check": a node falls back to ctx if, in 2024, the hourly change of its OWN SENSOR ln PM2.5
#           correlates with the change of the regional sensor mean less than HALF the median node does. Needs no true
#           PM, so a real box can run it, also at a new site (computed per unit, from the simulated sensor grids).
# PRE-REGISTERED (written before looking at the test result of any rule): a rule is KEPT if, against the proposed
# model, its test RMSE change is below 0 with the 95 % CI below 0 on seen stations AND it does not hurt unseen stations
# (change <= +0.1 %). Week-block bootstrap as in every experiment.
#   uv run python experiments/e19_fallback.py      -> data/6_experiments/final2/e19_*.csv
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/6_experiments/final2"
PREDS = sys.argv[2] if len(sys.argv) > 2 else "final_preds.npz"              # V5-FINAL: v5_preds.npz
MODEL = sys.argv[3] if len(sys.argv) > 3 else "mem-stack-aug"             # V5-FINAL: v5
BASE = sys.argv[4] if len(sys.argv) > 4 else "ctx"                         # V5-FINAL: ctx-aug (the fallback)
z = np.load(OUT / PREDS)
g0 = np.load(ROOT / "data/4_features/grid_u0.npz")
SPLIT, TRAIN_ST = g0["split"], np.flatnonzero(~g0["holdout"])


def rmse(p, y):
    return float(np.sqrt(np.mean((p - y) ** 2)))


# week-block paired bootstrap of the % RMSE change a vs b (as in every experiment)
def boot(pa, pb, y, row, n=4000):
    week = (row - row.min()) // 168
    sa, sb = np.bincount(week, ((pa - y) ** 2).sum(1)), np.bincount(week, ((pb - y) ** 2).sum(1))
    sa, sb = sa[sb > 0], sb[sb > 0]
    idx = np.random.default_rng(0).integers(0, len(sa), (n, len(sa)))
    d = 100 * (np.sqrt(sa[idx].sum(1) / sb[idx].sum(1)) - 1)
    return round(100 * (np.sqrt(sa.sum() / sb.sum()) - 1), 3), round(np.percentile(d, 2.5), 3), round(np.percentile(d, 97.5), 3)


# rule A: per station, proposed vs ctx on its own 2024 validation windows
def rule_a():
    fall = set()
    for i in np.unique(z["val_station"]):
        k = z["val_station"] == i
        if rmse(z[f"val_{MODEL}"][k], z["val_y"][k]) >= rmse(z[f"val_{BASE}"][k], z["val_y"][k]):
            fall.add((int(i), None))                           # None = every unit of that station
    return fall


# rule B: per (station, unit), corr of own sensor change with the regional sensor change in 2024
def rule_b():
    corr = {}
    for u in range(3):
        X = np.load(ROOT / f"data/4_features/grid_u{u}.npz")["X"]
        s25 = np.where(X[:, :, 22] > 0, X[:, :, 0], np.nan)     # the box's own ln PM2.5 (measured hours)
        val = SPLIT == "val"
        reg = np.nanmean(s25[:, TRAIN_ST], 1)
        dr = np.diff(reg[val])
        for i in range(s25.shape[1]):
            di = np.diff(s25[val, i])
            ok = np.isfinite(di) & np.isfinite(dr)
            corr[(i, u)] = np.corrcoef(di[ok], dr[ok])[0, 1] if ok.sum() > 500 else np.nan
    limit = 0.5 * np.nanmedian(list(corr.values()))
    return {k for k, c in corr.items() if not c >= limit}, corr, limit   # NaN (too little data) also falls back


def apply(fall, name):
    p = z[f"{name}_{MODEL}"].copy()
    st, un = z[f"{name}_station"], z[f"{name}_unit"]
    for i, u in fall:
        k = (st == i) if u is None else (st == i) & (un == u)
        p[k] = z[f"{name}_{BASE}"][k]
    return p


def main():
    names = g0["stations"]
    fa, (fb, corr, limit) = rule_a(), rule_b()
    print("rule A falls back at:", sorted({names[i] for i, _ in fa}))
    print(f"rule B limit {limit:.3f}; falls back at:", sorted({f"{names[i]} (unit {u})" for i, u in fb}))
    rows = []
    for name in ("seen", "unseen"):
        y, row = z[f"{name}_y"], z[f"{name}_row"]
        ref = z[f"{name}_{MODEL}"]
        for rule, fall in (("A: validation check", fa), ("B: no-truth check", fb)):
            change, lo, hi = boot(apply(fall, name), ref, y, row)
            rows.append(dict(rule=rule, stations=name, rmse_change_vs_model_pct=change, ci_low=lo, ci_high=hi,
                             skill=100 * (1 - rmse(apply(fall, name), y) / np.sqrt(np.mean(y ** 2)))))
        rows.append(dict(rule="(proposed model, no rule)", stations=name, skill=100 * (1 - rmse(ref, y) / np.sqrt(np.mean(y ** 2)))))
    res = pd.DataFrame(rows)
    verdict = []
    for rule in ("A: validation check", "B: no-truth check"):
        r = res[res.rule == rule].set_index("stations")
        verdict.append(dict(rule=rule, kept=bool(r.loc["seen", "ci_high"] < 0 and r.loc["unseen", "rmse_change_vs_model_pct"] <= 0.1)))
    res.to_csv(OUT / "e19_results.csv", index=False)
    pd.DataFrame(verdict).to_csv(OUT / "e19_verdict.csv", index=False)
    pd.Series({f"{names[i]}|u{u}": c for (i, u), c in corr.items()}).to_csv(OUT / "e19_rule_b_corr.csv")
    print(res.round(3).to_string(index=False))
    print(pd.DataFrame(verdict).to_string(index=False))


if __name__ == "__main__":
    main()
