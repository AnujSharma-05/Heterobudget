# Implementation decisions

- PyG `HeterophilousGraphDataset` provides the official benchmark splits and is used without additional preprocessing or retuning on test data.
- `LayerNorm(hidden_channels, elementwise_affine=False)` is the default for tied/untied fairness.
- GCN convolution defaults are explicit and shared: `bias=True`, `add_self_loops=True`, `normalize=True`, and `cached=False`.
- `residual_gcn` is a compatibility alias for `weight_tied_resgcn`; it is deduplicated so the same architecture is not presented as two results. It is not the untied residual model.
- The tied and untied residual GCNs use ReLU. The tied model reuses one `GCNConv`; the untied model owns an independent `GCNConv` per propagation layer.
- All official splits and seeds are retained in configuration; pilot runs may use subsets for debugging.
- Failed runs are recorded in JSONL with status and traceback text rather than omitted.
- Local homophily is computed only for descriptive post-hoc analysis and never passed to a model.
