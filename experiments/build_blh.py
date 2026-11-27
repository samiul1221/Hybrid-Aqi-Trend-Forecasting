# Build the ERA5 boundary-layer (mixing) height H on the same grid as data/4_features/grid_u*.npz, for E18.
# Why: the urban box model  dC/dt = S/H - (U/L)(C - C_b) - (1/H)(dH/dt)(C - C_top)  says PM is diluted when the
# mixing layer grows (morning) and trapped when it collapses (evening / winter nights). None of our inputs has H.
# Alignment (no future): the IST hour that starts at UTC hh:30 has its midpoint at UTC hh+1:00, which is an ERA5
# time step. We take that ONE value (no smoothing over the next hour, unlike the other weather in notebook 01).
# Open-Meteo archive, models=era5, timezone=GMT (project rule). Output: data/4_features/blh.npz  H [hour, station] (m).
#   uv run python experiments/build_blh.py
import time
from pathlib import Path
import httpx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
g = np.load(ROOT / "data/4_features/grid_u0.npz")
ts, stations, static, split = g["ts"], g["stations"], g["static"], g["split"]


# hourly H (m) of one place, as {UTC epoch of the ERA5 time step: value}
def fetch_blh(lat, lon):
    params = dict(latitude=round(float(lat), 4), longitude=round(float(lon), 4), start_date="2017-12-31",
                  end_date="2026-10-01", hourly="boundary_layer_height", models="era5", timezone="GMT")
    for attempt in range(5):                            # the free API sometimes drops the connection: wait and retry
        try:
            r = httpx.get("https://archive-api.open-meteo.com/v1/archive", params=params, timeout=180)
            r.raise_for_status()
            break
        except httpx.HTTPError as e:
            print("  retry after error:", type(e).__name__, flush=True)
            time.sleep(60)
    else:
        raise RuntimeError(f"download failed for {lat}, {lon}")
    h = r.json()["hourly"]
    epoch = (pd.to_datetime(h["time"], utc=True) - pd.Timestamp(0, tz="UTC")) // pd.Timedelta("1s")
    return pd.Series(np.array(h["boundary_layer_height"], dtype=float), index=epoch)


H = np.full((len(ts), len(stations)), np.nan, np.float32)
for i, (name, (lat, lon)) in enumerate(zip(stations, static[:, :2])):
    s = fetch_blh(lat, lon)
    H[:, i] = s.reindex(ts + 1800).to_numpy()          # value at the midpoint of the IST hour starting at ts
    print(f"{name:40s} filled {np.isfinite(H[:, i]).mean():.3f}  median {np.nanmedian(H[:, i]):.0f} m", flush=True)
    time.sleep(10)                                      # free API: be polite

for part in ("train", "val", "test"):
    print(part, "filled:", round(float(np.isfinite(H[split == part]).mean()), 3))
np.savez_compressed(ROOT / "data/4_features/blh.npz", H=H, ts=ts, stations=stations)
print("saved data/4_features/blh.npz", H.shape)
