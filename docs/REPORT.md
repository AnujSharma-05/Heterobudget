# HeteroBudget: Partial Experimental Report

## Abstract

HeteroBudget asks whether tying the propagation weights in a residual graph convolution can reduce parameter count while retaining node-classification performance on heterophilic graphs. The experiment pipeline is implemented and the five benchmark datasets load with their official masks. The requested benchmark sweep is not complete: six of 970 planned run records finished, all on split 0 with seed 1. Those initial results are reported below as a pilot only. They do not support a general performance claim.

## Research question and motivation

In a graph neural network (GNN), a node updates its representation by combining its current features with information aggregated from neighboring nodes. This inductive bias can help when connected nodes have related labels. Under heterophily, connected nodes often have different labels, so indiscriminate neighbor mixing can be unhelpful. Residual connections provide a direct path for retaining the current representation while a graph-convolution step adds neighborhood information.

The comparison isolates one architectural choice. Both residual GCN variants use an input projection, repeated hidden-state propagation, residual updates, ReLU, dropout, non-affine LayerNorm, and a classifier. The tied model reuses one `GCNConv` module at each propagation step; the untied model has a distinct convolution per step. Thus tying changes the number of distinct learned propagation weights, not the number of propagation operations. Lower parameter count alone is not evidence of lower runtime or memory use.

The feature-only MLP is a control that ignores graph edges. The plain GCN is a standard graph-propagation baseline. These comparisons are important because a weight-sharing result is not meaningful without feature-only and conventional graph baselines.

## Method

### Data and metrics

The loader uses PyTorch Geometric's official `HeterophilousGraphDataset` masks for Roman-Empire, Amazon-Ratings, Minesweeper, Tolokers, and Questions. Each provides ten official splits. The loader checks graph dimensions, finite features, labels, edge indices, mask dimensions, split counts, nonempty masks, and train/validation/test non-overlap. All five datasets were loaded and validated locally.

Accuracy is the primary metric for Roman-Empire and Amazon-Ratings. ROC-AUC is primary for Minesweeper, Tolokers, and Questions; a test split without the required classes is recorded as an explicit evaluation failure rather than a fabricated score. Macro-F1 is supplementary.

### Training and selection

The checked-in baseline uses hidden width 64 and depth 4. For each model/run, the same two optimizer trials are considered: learning rates 0.01 and 0.005, with weight decay 0.0005 and dropout 0.5. Each fit uses full-batch cross-entropy, a maximum of 500 epochs, and patience 100. Validation metrics control early stopping, best-checkpoint restoration, and selection between trials. Test metrics are computed only for the selected checkpoint and are not used for tuning.

The experiment runner stores resolved configuration snapshots, actual trainable parameter counts, split count, software/runtime metadata, validation outcomes, and test metrics in JSONL. Successful trials have checkpoint files and can be reused on resume. Exceptions during fitting or test evaluation include their tracebacks in the raw logs.

The tied-versus-untied parameter-matched configuration searches integer widths from 8 through 128. It records both realized parameter counts and relative difference, and rejects a pair outside the 5% tolerance. The selected widths are dataset- and depth-specific. This search was checked for the three initial datasets at depths 4 and 8, but those models have not yet been trained in the benchmark sweep.

## Results to date

The six successful records are shown in [the generated summary](../results/aggregated/summary.md); the table and [parameter plot](../results/figures/test_metric_vs_parameters.png) were generated from `results/raw/phase3/runs.jsonl`. There are zero logged failed runs. The run counts are:

| Dataset | Model | Split | Seed | Test metric | Trainable parameters |
|---|---|---:|---:|---:|---:|
| Roman-Empire | MLP | 0 | 1 | 0.6615 accuracy | 28,754 |
| Roman-Empire | GCN | 0 | 1 | 0.3653 accuracy | 28,754 |
| Roman-Empire | Weight-tied residual GCN | 0 | 1 | 0.7963 accuracy | 24,594 |
| Roman-Empire | Untied residual GCN | 0 | 1 | 0.8034 accuracy | 37,074 |
| Amazon-Ratings | MLP | 0 | 1 | 0.4359 accuracy | 27,909 |
| Amazon-Ratings | GCN | 0 | 1 | 0.4604 accuracy | 27,909 |

On this single Roman-Empire split, the tied model has 12,480 fewer trainable parameters than the untied model (24,594 versus 37,074), while its test accuracy is 0.0071 lower (0.7963 versus 0.8034). This is an observed parameter/performance trade-off for one split, not evidence that the models are statistically equivalent or that tying generalizes. The untied model is not identical to `residual_gcn`: that compatibility name aliases the tied model and is deduplicated only against `weight_tied_resgcn`.

There are also negative observations. On this Roman-Empire split, the plain GCN's accuracy (0.3653) is below the MLP's (0.6615), despite both having 28,754 parameters. This warns against assuming that neighborhood aggregation always helps under heterophily. On Amazon-Ratings, the GCN is above the MLP by 0.0245, but the tied and untied residual variants have not been run there yet. Neither one-split contrast should be generalized.

Each table row has one run. Therefore its standard deviation is reported as 0.0000 by the aggregation rule but is not an estimate of population variability. The planned across-split and across-seed comparisons are necessary before making claims about relative performance.

## Compute projection and completeness

One full Roman-Empire tied depth-4 run on CPU, including two tuning fits and final test evaluation, took 370.62 seconds. The planned configs represent 970 model/split/seed run records and 1,940 tuning fits. A simple extrapolation at the measured run time is about 359,502 seconds, or 99.9 CPU hours. Graph sizes and model types vary, so this is a rough projection rather than a promised duration.

The current six successes are a small subset of the initial baseline sequence. The other split-0 baseline jobs, remaining official splits, parameter-matched training, ablations, Tolokers and Questions baseline runs, extra seeds, and GraphSAGE remain unrun. The batch stopped without recording Python-level failures for the uncompleted jobs; they must be resumed or launched. The runner's resume keys allow completed runs to be skipped.

## Prior work and scope

Weight tying in GNNs is not new and is not claimed as a contribution here. Deep GNN and weight-sharing work predates this empirical study. H2GCN and GPR-GNN are relevant heterophily-oriented architectures, but neither is implemented as a baseline in the current sweep.

- Platonov et al., [“A Critical Look at the Evaluation of GNNs under Heterophily: Are We Really Making Progress?” (ICLR 2023)](https://arxiv.org/abs/2302.11640): benchmark datasets, splits, metrics, and standard baselines.
- Li et al., [“Training Graph Neural Networks with 1000 Layers” (ICML 2021)](https://proceedings.mlr.press/v139/li21o.html): deep GNN training and parameter-sharing context.
- Zhu et al., [“Beyond Homophily in Graph Neural Networks: Current Limitations and Effective Designs” (NeurIPS 2020)](https://proceedings.neurips.cc/paper/2020/hash/58ae23d878a47004366189884c2f8440-Abstract.html): H2GCN and heterophily-oriented design.
- Chien et al., [“Adaptive Universal Generalized PageRank Graph Neural Network” (2021)](https://arxiv.org/abs/2006.07988): GPR-GNN, a relevant propagation baseline.
- [PyG `HeterophilousGraphDataset` documentation](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.datasets.HeterophilousGraphDataset.html): data loading API used by this project.

## Reproduction

From the repository root, install dependencies and run the desired phase configuration:

```powershell
python -m pip install -r requirements.txt
python -m pytest -q
python -m heterobudget.cli experiment --config configs/experiments/baseline.yaml
python -m heterobudget.cli experiment --config configs/experiments/parameter_budget.yaml
python -m heterobudget.cli experiment --config configs/experiments/ablations.yaml
python -m heterobudget.cli experiment --config configs/experiments/extended.yaml
python -m heterobudget.cli experiment --config configs/experiments/extra_models.yaml
python -m heterobudget.evaluation.reporting --input results/raw/phase3/runs.jsonl --expected-runs 970
```

The raw `runs.jsonl` and `trials.jsonl` are excluded from version control by design; summary artifacts must be regenerated from the local raw records. Keep the raw records and saved configurations when continuing the sweep.
