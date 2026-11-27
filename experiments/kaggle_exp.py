"""
Push / check / download the research experiments on Kaggle (default account samiulseikh; --as <user> for another).

    uv run python experiments/kaggle_exp.py dataset                       # upload data/4_features/wind_cpcb.npz
    uv run python experiments/kaggle_exp.py push wind [--smoke]           # teacher wind experiment (GPU)
    uv run python experiments/kaggle_exp.py push probe                    # model-free probes (CPU)
    uv run python experiments/kaggle_exp.py status wind
    uv run python experiments/kaggle_exp.py get wind                      # -> data/6_experiments/wind/
    uv run python experiments/kaggle_exp.py features --as samseikh        # copy aqi-features to another account
    uv run python experiments/kaggle_exp.py logs final2 --as seikhsam     # finished arms so far of a RUNNING kernel
                                                                          # (needs kaggle CLI >= 2.2.5: uv tool install kaggle --with six)
    uv run python experiments/kaggle_exp.py push final --as samseikh      # run on that account (its own GPU quota)

Every experiment is a notebook built by experiments/exp_<name>.py (it re-uses notebook 04's own cells).
"""

import importlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER = "samiulseikh"
ACCOUNTS = {"samiulseikh": "KAGGLE_API2", "samseikhnsut": "KAGGLE_API", "samseikh": "KAGGLE_API3", "seikhsam": "KaGGLE_API4"}
STAGING = ROOT / "kaggle" / "_staging"


# the token of the chosen account (.env keys in ACCOUNTS; KAGGLE_API_TOKEN also accepted for samiulseikh)
def load_token():
    env = dict(line.split("=", 1) for line in (ROOT / ".env").read_text().splitlines() if "=" in line)
    key = env.get("KAGGLE_API_TOKEN") if USER == "samiulseikh" and "KAGGLE_API_TOKEN" in env else env[ACCOUNTS[USER]]
    os.environ["KAGGLE_API_TOKEN"] = key.strip()


# the big grids dataset under the current account (hard links: no second 1.9 GB copy on disk)
def features(src_name="4_features", slug="aqi-features"):          # E17: --src 4_features_h0 --slug aqi-features-h0
    src, folder = ROOT / "data" / src_name, STAGING / f"{slug}-{USER}"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    for name in ("grid_u0.npz", "grid_u1.npz", "grid_u2.npz", "kd_windows.parquet", "windows_A.parquet", "windows_B.parquet"):
        os.link(src / name, folder / name)
    meta = {"title": f"AQI features {src_name}"[:50], "id": f"{USER}/{slug}", "licenses": [{"name": "CC0-1.0"}]}
    (folder / "dataset-metadata.json").write_text(json.dumps(meta))
    exists = subprocess.run(["kaggle", "datasets", "status", f"{USER}/{slug}"], capture_output=True).returncode == 0
    # run from inside STAGING with a short relative folder: the kaggle CLI's resumable upload breaks on the full path
    args = ["datasets", "version", "-p", folder.name, "-m", "update"] if exists else ["datasets", "create", "-p", folder.name]
    print(">", "kaggle", *args)
    subprocess.run(["kaggle", *args], check=True, cwd=STAGING)


def kaggle(*args, check=True):
    print(">", "kaggle", *args)
    return subprocess.run(["kaggle", *args], check=check)


# small private datasets next to the big grids: measured CPCB wind (E1), ERA5 mixing height (E18)
SMALL = {"wind": ("aqi-wind-cpcb", "wind_cpcb.npz", "AQI measured CPCB wind"),
         "blh": ("aqi-blh", "blh.npz", "AQI ERA5 boundary layer height")}
def dataset(which="wind"):
    slug, file, title = SMALL[which]
    folder = STAGING / slug
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    shutil.copy2(ROOT / "data/4_features" / file, folder)
    meta = {"title": title, "id": f"{USER}/{slug}", "licenses": [{"name": "CC0-1.0"}]}
    (folder / "dataset-metadata.json").write_text(json.dumps(meta))
    exists = subprocess.run(["kaggle", "datasets", "status", f"{USER}/{slug}"], capture_output=True).returncode == 0
    args = ["datasets", "version", "-p", slug, "-m", "update"] if exists else ["datasets", "create", "-p", slug]
    print(">", "kaggle", *args)
    subprocess.run(["kaggle", *args], check=True, cwd=STAGING)     # from inside STAGING (the CLI breaks on the full path)


# build the experiment notebook and push it
def push(name, smoke=False, data=None):                           # data: use another grids dataset (E17)
    exp = importlib.import_module(f"exp_{name}")
    folder = STAGING / f"aqi-exp-{name}"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    nb = exp.build(smoke)
    (folder / "exp.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    meta = {"id": f"{USER}/aqi-exp-{name}", "title": f"aqi-exp-{name}", "code_file": "exp.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": exp.GPU, "enable_internet": False,
            "dataset_sources": [d.replace("samiulseikh/", f"{USER}/").replace("/aqi-features", f"/{data}") if data else
                                d.replace("samiulseikh/", f"{USER}/") for d in exp.DATASETS],
            "kernel_sources": [k.replace("samiulseikh/", f"{USER}/") for k in getattr(exp, "KERNELS", [])]}
    if exp.GPU:
        meta["machine_shape"] = "NvidiaTeslaT4"
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    kaggle("kernels", "push", "-p", str(folder))


def get(name):
    out = ROOT / "data" / "6_experiments" / name
    out.mkdir(parents=True, exist_ok=True)
    kaggle("kernels", "output", f"{USER}/aqi-exp-{name}", "-p", str(out))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    if "--as" in sys.argv:
        USER = sys.argv[sys.argv.index("--as") + 1]
    load_token()
    cmd = sys.argv[1]
    opt = lambda flag, default=None: sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default
    if cmd == "dataset":                                   # dataset [wind|blh]
        dataset(sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else "wind")
    elif cmd == "features":
        features(opt("--src", "4_features"), opt("--slug", "aqi-features"))
    elif cmd == "push":
        push(sys.argv[2], smoke="--smoke" in sys.argv, data=opt("--data"))
    elif cmd == "status":
        kaggle("kernels", "status", f"{USER}/aqi-exp-{sys.argv[2]}")
    elif cmd == "get":
        get(sys.argv[2])
    elif cmd == "logs":                                   # stream the live log for a minute, keep the per-arm result lines
        proc = subprocess.Popen(["kaggle", "kernels", "logs", "-f", f"{USER}/aqi-exp-{sys.argv[2]}"],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        try:
            log = proc.communicate(timeout=60)[0]
        except subprocess.TimeoutExpired:                 # -f never ends while the kernel runs: stop after a minute
            proc.kill()
            log = proc.communicate()[0]
        lines = [line for line in log.splitlines() if line.startswith("{'") or "VERDICT" in line]
        print("\n".join(lines) if lines else log[-2000:])
