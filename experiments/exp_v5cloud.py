# V5-FINAL, stage 1 of 2 (GPU, data v2): the CLOUD of architecture v5, trained from scratch on the full training data.
# The cloud graph model T1 (graph of all nodes + distance prior, weather of hour t only) is trained on the training years
# 2018-2023 of the 27 training stations: 3 fold models (each without one block of training hours +- 30 h, overlap
# asserted 0) give the OUT-OF-FOLD forecasts of the training years; the final model gives 2024 and 2025-26.
# For every (unit, hour, station) it keeps the graph model's own +1..+3 h forecast for THAT box (the v5 "personal
# forecast", 6 bytes per box per hour); the 5 hold-out boxes join the graph of all 32 nodes at val / test time (their
# sensor data is an input, their true PM never is). Also kept: the regional mean (G) and the trained final model.
# Same code as idea 20 (exp_pcloud.py, verified 24 Nov), plus saving the GNN weights.
# Output: gnn_personal.npz (P0..P2 [hour, 32, 6]), gnn_regional.npz (G0..G2), gnnreg_check.csv, cloud_gnn_T1_final.pt
from nb import md, notebook
import exp_pcloud as pc

GPU = True
DATASETS = ["samiulseikh/aqi-features"]


def build(smoke):
    nb = pc.build(smoke)
    done = False
    for c in nb["cells"]:
        if c["cell_type"] == "code" and "    del final_model\n" in c["source"]:
            c["source"] = c["source"].replace(
                "    del final_model\n",
                "    torch.save(final_model.state_dict(), OUT / f\"cloud_gnn_{run}_final.pt\")   # the trained cloud model\n"
                "    del final_model\n", 1)
            done = True
    assert done, "final-model cell not found"
    nb["cells"][0] = md("# V5-FINAL stage 1: the v5 cloud graph model (personal forecast for every box, out-of-fold)")
    return notebook(nb["cells"])
