# Experiment protocol

1. Merge an experiment YAML override into `configs/default.yaml`; reject unknown keys and invalid values.
2. Load the official PyG dataset split and validate graph dimensions and non-overlapping masks.
3. Seed Python, NumPy, PyTorch, and CUDA before model initialization.
4. For each configured tuning trial, train with full-batch cross-entropy on training nodes and evaluate validation metrics after each epoch.
5. Use only validation metrics for early stopping, checkpoint restoration, and selection among the same configured trials for each model.
6. Evaluate the selected checkpoint on the test nodes once; test metrics never choose a model or hyperparameter.
7. Resume completed trials and runs from their keys and checkpoints; record failures with tracebacks.
8. Record the actual parameter count, split count, model configuration, timings, versions, and outcomes in raw JSONL.

Parameter-matched experiments search integer widths and record both realized parameter counts. A pair is run only when its relative count difference is within the configured tolerance (5% by default). `residual_gcn` aliases `weight_tied_resgcn`; it is not identical to `untied_resgcn`, so the tied and untied models remain separate results.

Accuracy is primary for Roman-Empire and Amazon-Ratings. ROC-AUC is primary for Minesweeper, Tolokers, and Questions. Macro-F1 is supplementary.
