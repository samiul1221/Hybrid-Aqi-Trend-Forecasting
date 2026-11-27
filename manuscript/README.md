# SplitMem manuscript (IEEE journal format)

| file | what it is |
|---|---|
| `main.tex`, `refs.bib` | the paper (IEEEtran, BibTeX); sections follow the IEEE reference papers in `docs/papers/` |
| `SplitMem.pdf` | compiled paper (8 pages) |
| `figures/fig1_architecture.pdf` | Fig. 1, vector render of `docs/aqi-v3 final.drawio.svg` (`render_fig1.py`); editable source `fig1_architecture.drawio` |
| `figures/fig_detailed_architecture.drawio` | detailed shapes diagram (not used in the paper; for an appendix) |
| `figures/fig_stack.pdf`, `fig_messages.pdf` | result plots made by `make_figures.py` from `data/6_experiments/` |
| `tables/*.tex` | table bodies made by `make_tables.py` from the raw result CSVs, never edited by hand |

Rebuild: `python make_tables.py && python make_figures.py`, then compile `main.tex` (pdflatex, bibtex, pdflatex x2).

## Where each number comes from
| number in the paper | result file |
|---|---|
| stack table, Fig. 2 | `data/6_experiments/split/split_results.csv`, `split_bootstrap.csv`, `memory/results.csv`, `memory/bootstrap.csv` |
| memory ablation and placebo | `memory/results.csv`, `memory/bootstrap.csv` |
| cloud graph model and wind | `wind/wind_results.csv`, `wind_bootstrap.csv` |
| stale / missing broadcast | `buffer/results.csv` |
| messages, Fig. 3 | `fusion/B_event_triggered.csv`, `trigger/trigger_results.csv` |
| training size, width, losses | `moredata/bootstrap.csv`, `split/split_bootstrap.csv` |
| text only (no CSV read by a script): v1 copy result (20.8 / 14.0 / 15.0), sensor power subsets, clustering, CPCB category 43 % / 71 % | `docs/EXPERIMENTS.md`, `docs/ABLATION_FINDINGS.md`, `data/6_experiments/probe/`, `netctx/` |
| -3.4 % / -4.3 % RMSE (full stack vs box alone) | derived from mean skills (`tables/derived.txt`); no direct bootstrap yet |

## Before submission
- All sensors are simulated: say so in every claim (the paper does).
- Check `refs.bib`: entries 1-14 come from the PDFs in `docs/papers/` (end pages inferred from page counts, verify); the last 9 (Hinton, LightGBM, GAT, Transformer, GLU, ERA5, Huber, consensus, AdamW) were written from memory.
- Fill in department and e-mail addresses, and the AI-assistance disclosure if the venue requires it.
- Run the final stack on 1 M windows (E11) and the two-model fallback (E12); add a direct bootstrap for mem vs box alone.
- Phrase overlap with the reference PDFs (8-gram) is 0.00 % (`academic-humanize/scripts/overlap.py`); also run the venue's own similarity checker.

## Notes for the v5 rewrite: baseline comparison (added 27 Nov 2026)
The paper still describes v3; the rewrite to v5 needs a "Comparison with baselines" table. Phase 1 is done, phases
2 (graph models) and 3 (TransNet official code) are in progress; plan and full table in `docs/BASELINES.md`.

| number | result file |
|---|---|
| single-box baselines vs v5 (skill, PM2.5 +1 h RMSE, R², RMSE vs v5 with week-block CI) | `data/6_experiments/basebox/results.csv`, `baseline_preds.npz`, `compare_v5.txt` (made by the scoring snippet in `docs/BASELINES.md` section "Results, phase 1") |
| v5 / v4 / box-alone rows of the same table | `data/6_experiments/v5final/results.csv`, `v5_preds.npz` |

What to say (and how to say it honestly):
- Every baseline gets the SAME inputs as our box (23 simulated sensor features, 24 h window, current-hour context), the
  same target, the same 2.59 M training windows, 3 seeds, and exactly the same test windows as v5 (asserted).
- v5 has lower error than every single-box baseline: +5.3 to +7.8 % RMSE for the neural / boosted models, +13 % for
  DLinear, +30 % for persistence; all 95 % week-block CIs exclude 0, seen and unseen stations.
- The strongest single-box models (PatchTST, GRU) are about 1 skill point BETTER than our box-alone GDC-CNN. Say it:
  the gain of v5 comes from the network part (personal forecast + node memory), not from a better box backbone. It is
  also a fair point that PatchTST needs 594 k parameters vs 15.8 k (not deployable on the ESP32 at our budget).
- Name them "re-implemented following [ref]" (DLinear, PatchTST, TSMNet-lite: our reading of TSMNet, no official
  code); LightGBM, LSTM, GRU are standard. Cite: DLinear (Zeng et al., AAAI 2023), PatchTST (Nie et al., ICLR 2023),
  TSMNet (Applied Soft Computing 2025, in docs/papers), LightGBM (Ke et al., NeurIPS 2017).
- Published papers' own numbers (other cities, reference-monitor inputs) are NOT comparable to ours; compare only
  inside this table. Papers needing satellite, traffic, CTM or gridded inputs are cited in related work only (reasons in
  `docs/BASELINES.md`).
- Phase 3 (official TransNet code, in progress): say "official implementation (MIT), inputs built causally". Their
  released preprocessing is non-causal (whole-series VMD, scalers / PCA on all years, gap filling with future values);
  we did not copy that. Two quirks of the official code kept as is (we evaluate their code): radians vs degrees in the
  wind graph, no gradient for the diffusion coefficients. Details in `docs/BASELINES.md`.
- Phase 3 result: the official TransNet code scores skill -3.2 / -2.2 (their recipe) and 11.7 / 13.2 (our recipe) vs
  v5 23.3 / 24.1; our TransNet-style re-implementation 22.6 / 23.4. Report both, say inputs are causal box-sensor data
  and the horizon is +1-3 h (it was designed for +72 h on reference inputs); do not claim it is "bad" in general.
  Final table of all 19 models + figures: share repo (github.com/samiul1221/cloud-edge-aqi-forecasting, private),
  `results/tables/comparison_{seen,unseen}.csv`, `results/figures/`.
