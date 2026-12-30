# HeteroBudget

Reproducible code for comparing weight-tied and untied residual GCNs on node-classification benchmarks with different levels of homophily. This repository is an empirical study; it does not claim architectural novelty or state-of-the-art results.

## Setup

```powershell
python -m venv .venv
& .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Quick start

```powershell
python -m heterobudget.cli inspect --dataset Roman-Empire
python -m heterobudget.cli train --dataset Roman-Empire --model weight_tied_resgcn --split 0 --seed 1 --epochs 5
python -m pytest -q
```

Supported models: `mlp`, `gcn`, `residual_gcn`, `graphsage`, `untied_resgcn`, and `weight_tied_resgcn`.

The five heterophily datasets use PyTorch Geometric's predefined masks. Accuracy is primary for Roman-Empire and Amazon-Ratings; ROC-AUC is primary for Minesweeper, Tolokers, and Questions. Runs append JSON Lines records to `results/raw/runs.jsonl`.

The 5-epoch command is a smoke test, not a benchmark result. Full benchmark experiments have not yet been completed.
