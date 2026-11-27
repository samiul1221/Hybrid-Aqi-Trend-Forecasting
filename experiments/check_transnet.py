# check (laptop, CPU): exp_transnet's loop-free DirectionalWeights / diffusion and masked loss give the SAME numbers
# as the official TransNet code (experiments/transnet_official/). Run: uv run python experiments/check_transnet.py
import math, time, copy
import numpy as np, torch
from torch import nn
from torch.nn import functional as F
import exp_transnet as et

g = dict(torch=torch, nn=nn, F=F, np=np, math=math, time=time, copy=copy, H=6)
exec(et.OFFICIAL_HEAD, g)
for c in et.official_classes():
    exec(c, g)
rng = np.random.default_rng(0)
lat, lon = 28.6 + rng.random(6) * 0.3, 77.1 + rng.random(6) * 0.3
g.update(lat=lat, lon=lon)
exec(et.FAST, g)
fast = g["make_transnet"](np.arange(6))
orig = copy.deepcopy(fast)
orig.__class__, orig.directional_weights.__class__ = g["TransNet"], g["DirectionalWeights"]    # official methods back
fast.to("cpu"), orig.to("cpu")
fast.eval(), orig.eval()
x = torch.randn(3, 24, 6, 43)
with torch.no_grad():
    a, b = orig(x), fast(x)
print("forward, max |official - fast|:", float((a - b).abs().max()), "| output", tuple(b.shape))
assert torch.allclose(a, b, atol=1e-4), "fast TransNet differs from the official one"

exec(et.LOSS.split("@torch.no_grad()")[0], g)                    # official_loss
p, y = torch.randn(3, 12, 6), torch.randn(3, 12, 6)
mae0, ioa0 = g["custom_loss"]()(p, y)
mae1, ioa1 = g["official_loss"](p, y, torch.ones_like(y))
print("loss, official vs masked (no missing):", float(mae0), float(mae1), float(ioa0), float(ioa1))
assert torch.allclose(mae0, mae1) and torch.allclose(ioa0, ioa1, atol=1e-6)
print("check_transnet: OK")
