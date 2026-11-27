# V4-FINAL, stage 1 of 2 (GPU, data v2): the CLOUD model of architecture v4, trained from scratch.
# The cloud graph model T1 (graph + distance prior, NO future weather), trained on the training years 2018-2023 of the
# 27 training stations: 3 fold models (each without one block of training hours +- 30 h) give the out-of-fold regional
# forecasts for the training years, the final model gives val / test. Identical code to E11a v2 (exp_gnnreg.py); run
# again under its own name so that V4-FINAL is one reproducible chain: cloud first, then the box (exp_v4final.py, which
# reads this kernel's gnn_regional.npz).
from exp_gnnreg import build, GPU, DATASETS   # noqa: F401  (kaggle_exp.py reads build, GPU, DATASETS from here)
