# Baselines phase 2, group 2 of 2 (see exp_basegraph.py): stbernt, wsdst, transnet
import exp_basegraph as e

GPU = True
DATASETS = e.DATASETS


def build(smoke):
    return e.build(smoke, "2")
