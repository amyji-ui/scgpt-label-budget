# How Many Labels Does scGPT Need?

Course project for CMU 11-781 / 02-741 *Generative AI for Biomedicine* (Fall 2026), by Amy Ji and Cindy Mai.

We fine-tuned [scGPT](https://github.com/bowang-lab/scGPT) for cell type annotation at four label budgets (500, 1,000, 5,000 and all 13,988 training cells). We compared it with frozen scGPT embeddings and three classical baselines (HVG, Harmony and scVI, each followed by logistic regression). Every method was tested on a sequencing batch it never saw during training (Smart-seq2) in the Luecken et al. human pancreas benchmark. All runs were scored by one frozen evaluation script, with macro F1 as the main metric.

## Results

| Method | Macro F1, 500 labels | Macro F1, all labels | Time per run, all labels |
|---|---|---|---|
| HVG + LR | **0.924** | **0.970** | 11 s (CPU) |
| Harmony + LR | 0.808 | 0.956 | 6 s (CPU) |
| scVI + LR | 0.685 | 0.956 | 6 min (GPU) |
| scGPT frozen + LR | 0.630 | 0.763 | 3 min (GPU) |
| scGPT fine-tuned | 0.787 | 0.919 | 2.2 h (GPU) |

Values are the mean of two seeds.

- HVG + logistic regression scored highest at every budget. Fine-tuned scGPT never caught up: its gap to HVG + LR shrank from 0.137 to 0.051 macro F1 but never closed.
- Fine-tuning was essential. It added about 0.16 macro F1 over frozen scGPT embeddings at every budget.
- With all labels, fine-tuning took about 700 times longer than HVG + LR.

Plots are in `plots/`, and the per-run and per-cell-type scores are in `results/test_smartseq2/`.

![Macro F1 against label budget](plots/budget_curve_macro_f1.png)

## Setup

Python 3.11 with [uv](https://github.com/astral-sh/uv). `requirements.txt` is an exact lock; its header explains each version pin.

```bash
uv venv --python 3.11 .venv && uv pip sync requirements.txt --python .venv/bin/python
```

The data and the checkpoint are not in the repository:

- `data/pancreas.h5ad`: human pancreas benchmark from [Luecken et al. 2022](https://doi.org/10.1038/s41592-021-01336-8)
- `scGPT_human/`: the pretrained whole-human checkpoint from the scGPT repository

## Pipeline

Run every script from the project root with `.venv/bin/python`.

| Step | Script | What it does |
|---|---|---|
| 0 | `util/00_preprocessing.py` | Exports matrices and builds the held-out-batch split and nested label budgets (2 seeds) |
| 1 | `util/01_finetuning.py` | Fine-tunes scGPT at each budget and seed (GPU) |
| 2 | `util/04_scgpt_embed.py`, `05_harmony_embed.py`, `06_scvi_embed.py` | Builds frozen scGPT, Harmony and scVI embeddings |
| 3 | `util/03_logreg.py --features {hvg, scgpt_frozen, harmony, scvi, scgpt_finetuned}` | Logistic regression with fixed settings at every budget |
| 4 | `util/02_evaluate.py` | Frozen scoring script; writes `metrics_summary.csv` and `metrics_per_type.csv` |
| 5 | `util/07_plots.py` | Budget curves, training time and flowchart in `plots/` |

`02_evaluate.py` checks its own SHA-256 hash against `util/02_evaluate.sha256` and refuses to score if the file has changed since it was frozen.

## Citation

Cui H, et al. scGPT: toward building a foundation model for single-cell multi-omics using generative AI. *Nature Methods* 21, 1470–1480 (2024).
