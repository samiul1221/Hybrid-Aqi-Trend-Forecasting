# Baselines phase 2, group 1 of 2 (see exp_basegraph.py): pm25gnn, wddstg, dggnn
import exp_basegraph as e

GPU = True
DATASETS = e.DATASETS


def build(smoke):
    return e.build(smoke, "1")
