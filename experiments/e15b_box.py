# Experiment 15b (laptop, no training): what the final box model means in practice, from its saved forecasts
# (data/6_experiments/final2/final_preds.npz, written by exp_final2.py; mean over 3 seeds).
#   1. severe events: does the box catch hours that are CPCB "Poor" or worse (PM2.5 > 90, PM10 > 250 ug/m3), and the
#      ONSETS (not Poor now, Poor at t+h)? Forecast level = (1 + true PM_t) exp(forecast change) - 1 (as the category
#      metric of the experiments). Reference: persistence (no change: never forecasts an onset).
#   2. 10-90 % intervals: split-conformal. On the validation year 2024, the 10th / 90th percentile of the error of each
#      output is added to the forecast; on test we check the coverage (should be 80 %) and the width.
#   3. per station: % RMSE change of the proposed model vs the box alone at EVERY station (are the gains everywhere?)
#   4. reconciliation (idea 7): the boxes of one unit at one hour should average to the regional forecast; move every
#      box by lam x (regional forecast - mean of the boxes' forecasts), lam fitted on 2024. Kill: weaker than -0.2 %.
#   uv run python experiments/e15b_box.py [folder]      -> e15b_*.csv in that folder (default data/6_experiments/final2)
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FOLDER = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/6_experiments/final2"
PREDS = sys.argv[2] if len(sys.argv) > 2 else "final_preds.npz"             # V5-FINAL: v5_preds.npz
POOR = {0: 90.0, 1: 250.0}
MODEL = sys.argv[3] if len(sys.argv) > 3 else "mem-stack-aug"            # V5-FINAL: v5
BASE_ARM = sys.argv[4] if len(sys.argv) > 4 else "ctx"
RHAT = sys.argv[5] if len(sys.argv) > 5 else "rhat_stack"                 # V5-FINAL: rhat_pers


def rmse(p, y):
    return float(np.sqrt(np.mean((p - y) ** 2)))


# recall, precision, false-alarm rate, CSI of a yes / no forecast
def scores(pred, true):
    tp, fp = (pred & true).sum(), (pred & ~true).sum()
    fn, tn = (~pred & true).sum(), (~pred & ~true).sum()
    return dict(events=int(true.sum()), recall=tp / max(tp + fn, 1), precision=tp / max(tp + fp, 1),
                false_alarm_rate=fp / max(fp + tn, 1), csi=tp / max(tp + fp + fn, 1))


def severe_events(z):
    rows = []
    for stations in ("seen", "unseen"):
        y, base = z[f"{stations}_y"], z[f"{stations}_base"]
        for j, (p, h) in enumerate([(0, 1), (0, 2), (0, 3), (1, 1), (1, 2), (1, 3)]):
            b = base[:, p]
            ok = np.isfinite(b)
            now, fut = b[ok], (1 + b[ok]) * np.exp(y[ok, j]) - 1
            was, true_ev = now > POOR[p], fut > POOR[p]
            for kind, mask in (("is Poor+", np.ones_like(was)), ("onset", ~was)):
                rows.append(dict(stations=stations, pollutant=["PM2.5", "PM10"][p], h=h, event=kind, model="persistence",
                                 **scores(was[mask], true_ev[mask])))
                for arm in (BASE_ARM, MODEL):
                    level = (1 + now) * np.exp(z[f"{stations}_{arm}"][ok, j]) - 1
                    rows.append(dict(stations=stations, pollutant=["PM2.5", "PM10"][p], h=h, event=kind, model=arm,
                                     **scores((level > POOR[p])[mask], true_ev[mask])))
    return pd.DataFrame(rows)


def intervals(z):
    rows = []
    err = z["val_y"] - z[f"val_{MODEL}"]                        # calibration on 2024 only
    lo, hi = np.percentile(err, 10, axis=0), np.percentile(err, 90, axis=0)
    for stations in ("seen", "unseen"):
        y, p, base = z[f"{stations}_y"], z[f"{stations}_{MODEL}"], z[f"{stations}_base"]
        for j in range(6):
            inside = (y[:, j] >= p[:, j] + lo[j]) & (y[:, j] <= p[:, j] + hi[j])
            b = base[:, 0 if j < 3 else 1]
            ok = np.isfinite(b)
            width_ug = (1 + b[ok]) * (np.exp(p[ok, j] + hi[j]) - np.exp(p[ok, j] + lo[j]))
            rows.append(dict(stations=stations, output=j, coverage=inside.mean(), width_ln=hi[j] - lo[j],
                             median_width_ug=float(np.median(width_ug))))
    return pd.DataFrame(rows)


def per_station(z):
    rows = []
    for stations in ("seen", "unseen"):
        y, st, unit = z[f"{stations}_y"], z[f"{stations}_station"], z[f"{stations}_unit"]
        for i in np.unique(st):
            k = st == i
            a, b = rmse(z[f"{stations}_{MODEL}"][k], y[k]), rmse(z[f"{stations}_{BASE_ARM}"][k], y[k])
            rows.append(dict(stations=stations, station=int(i), windows=int(k.sum()), rmse_change_pct=100 * (a / b - 1)))
    return pd.DataFrame(rows)


def reconcile(z):
    def adjusted(name, lam):
        p, r = z[f"{name}_{MODEL}"], z[f"{name}_{RHAT}"]
        g = pd.DataFrame({"u": z[f"{name}_unit"], "t": z[f"{name}_row"]}).groupby(["u", "t"]).ngroup().to_numpy()
        n = np.bincount(g)
        mean_p = np.stack([np.bincount(g, p[:, j]) / n for j in range(6)], 1)[g]
        mean_r = np.stack([np.bincount(g, r[:, j]) / n for j in range(6)], 1)[g]
        many = (n[g] >= 3)[:, None]                              # only hours with at least 3 boxes of the unit
        return p + lam * many * (mean_r - mean_p)
    lams = np.linspace(0, 1, 21)
    best = lams[np.argmin([rmse(adjusted("val", l), z["val_y"]) for l in lams])]
    rows = [dict(stations=s, lam=best, rmse_change_pct=100 * (rmse(adjusted(s, best), z[f"{s}_y"]) / rmse(z[f"{s}_{MODEL}"], z[f"{s}_y"]) - 1))
            for s in ("seen", "unseen")]
    return pd.DataFrame(rows)


def main():
    z = np.load(FOLDER / PREDS)
    ev, iv, ps, rc = severe_events(z), intervals(z), per_station(z), reconcile(z)
    for name, df in (("events", ev), ("intervals", iv), ("stations", ps), ("reconcile", rc)):
        df.to_csv(FOLDER / f"e15b_{name}.csv", index=False)
    pm25 = ev[(ev.pollutant == "PM2.5")].set_index(["stations", "event", "h", "model"])[["events", "recall", "precision", "false_alarm_rate", "csi"]]
    print(pm25.round(3).to_string())
    print(iv.groupby("stations")[["coverage", "width_ln", "median_width_ug"]].mean().round(3).to_string())
    print(ps.groupby("stations").rmse_change_pct.describe()[["count", "mean", "min", "max"]].round(2).to_string())
    print("stations improved:", ps.assign(better=ps.rmse_change_pct < 0).groupby("stations").better.agg(["sum", "count"]).to_string())
    print(rc.round(3).to_string())


if __name__ == "__main__":
    main()
