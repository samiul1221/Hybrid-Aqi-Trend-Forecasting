# Experiment 15a (laptop, no training): severe-event scores of the cloud graph model, so our tables can be compared
# with published ones (TransNet reports recall / precision / false alarms at a severe threshold).
# Event = PM at hour t+h is CPCB "Poor" or worse: PM2.5 > 90 or PM10 > 250 ug/m3 (the 24-h breakpoints applied to
# hourly values, a proxy). Onset = it was NOT Poor at hour t and IS Poor at t+h (the warnings that matter).
# Forecast level = (1 + PM_t) * exp(predicted change) - 1. Reference: persistence (PM_t+h = PM_t), which can never
# forecast an onset. Data: saved test forecasts of the best cloud graph model (aqi-exp-teachpred, hindcast with ERA5
# future weather), unit 0, the 27 training stations, 2025-26. The box model part (and intervals, reconciliation)
# needs saved box forecasts: it comes from the final combined run.
#   uv run python experiments/e15_events.py      -> data/6_experiments/events/cloud_events.csv
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
POOR = {0: 90.0, 1: 250.0}                                   # PM2.5, PM10 (ug/m3), CPCB "Poor" starts above these


# recall, precision, false-alarm rate and CSI of a yes/no forecast
def scores(pred, true):
    tp, fp = (pred & true).sum(), (pred & ~true).sum()
    fn, tn = (~pred & true).sum(), (~pred & ~true).sum()
    return dict(events=int(true.sum()), recall=tp / max(tp + fn, 1), precision=tp / max(tp + fp, 1),
                false_alarm_rate=fp / max(fp + tn, 1), csi=tp / max(tp + fp + fn, 1))


def main():
    g = np.load(ROOT / "data/4_features/grid_u0.npz")
    pred = np.load(ROOT / "data/6_experiments/teachpred/pred_best.npz")
    truth = np.load(ROOT / "data/6_experiments/teachpred/truth_unit0.npz")
    t, st = truth["t"], pred["stations"]
    pm = g["pm"]                                              # true CPCB PM [hour, station, (pm25, pm10)]
    rows = []
    for p, name in ((0, "PM2.5"), (1, "PM10")):
        for h in range(1, 7):
            j = p * 6 + h - 1                                 # y_hat order: pm25 h1..h6, pm10 h1..h6
            now, fut = pm[t][:, st, p], pm[t + h][:, st, p]
            ok = np.isfinite(now) & np.isfinite(fut) & (truth["y_mask"][:, :, j] > 0)
            now, fut, yhat = now[ok], fut[ok], pred["y_hat"][:, :, j][ok]
            level = (1 + now) * np.exp(yhat) - 1
            true_ev, was = fut > POOR[p], now > POOR[p]
            for kind, mask in (("is Poor+", np.ones_like(was)), ("onset", ~was)):
                rows.append(dict(pollutant=name, h=h, event=kind, model="cloud graph model",
                                 **scores((level > POOR[p])[mask], true_ev[mask])))
                rows.append(dict(pollutant=name, h=h, event=kind, model="persistence",
                                 **scores(was[mask], true_ev[mask])))
    out = pd.DataFrame(rows)
    folder = ROOT / "data/6_experiments/events"
    folder.mkdir(parents=True, exist_ok=True)
    out.to_csv(folder / "cloud_events.csv", index=False)
    show = out[out.h <= 3].set_index(["pollutant", "event", "h", "model"])[["events", "recall", "precision", "false_alarm_rate", "csi"]]
    print(show.round(3).to_string())


if __name__ == "__main__":
    main()
