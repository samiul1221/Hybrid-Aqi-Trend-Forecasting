# Idea 25 (GPU, data v2): a STRONGER CLOUD GNN through a longer training schedule. Everything the boxes receive comes
# from the graph model; its current schedule is light (20 000 samples per epoch, at most 40 epochs, patience 6, and the
# validation curve is noisy). Same model, same data, same out-of-fold folds; only the schedule changes:
#     samples_per_epoch 20 000 -> 60 000, max_epochs 40 -> 80, patience 6 -> 10
# Compared with exp_v4cloud (identical code, light schedule; final model +1..+6 h skill 24.89, regional skills
# 26.8-34.3). If the regional / per-station skill rises clearly, the box experiments are re-run on this GNN.
# PRE-REGISTERED: "stronger" if the final model's +1..+6 h skill on test rises by >= 0.3 points AND the mean regional
#   skill (6 outputs) rises by >= 0.3 points.
from nb import nb04_cells, code, md, patch, notebook
import exp_gnnreg as gr

GPU = True
DATASETS = ["samiulseikh/aqi-features"]


def build(smoke):
    nb = gr.build(smoke)
    for c in nb["cells"]:
        if "samples_per_epoch=20_000, max_epochs=40, patience=6," in c["source"]:
            c["source"] = c["source"].replace("samples_per_epoch=20_000, max_epochs=40, patience=6,",
                                              "samples_per_epoch=60_000, max_epochs=80, patience=10,   # idea 25: longer schedule")
            break
    else:
        raise AssertionError("settings cell of notebook 04 not found")
    nb["cells"][0]["source"] = "# Idea 25: the cloud graph model with a longer training schedule (out-of-fold regional forecasts)"
    return nb
