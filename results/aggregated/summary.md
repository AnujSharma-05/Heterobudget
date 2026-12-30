# Partial experimental results

Successful runs: 6; failed runs: 0.
Planned run records: 970.

| Dataset | Model | Variant | Task metric | Layers | Width | Parameters | Runs | Mean test metric +/- std. dev. |
|---|---|---|---|---:|---:|---:|---:|---:|
| Amazon-Ratings | gcn | - | accuracy | 4 | 64 | 27909 | 1 | 0.4604 +/- 0.0000 |
| Amazon-Ratings | mlp | - | accuracy | 4 | 64 | 27909 | 1 | 0.4359 +/- 0.0000 |
| Roman-Empire | gcn | - | accuracy | 4 | 64 | 28754 | 1 | 0.3653 +/- 0.0000 |
| Roman-Empire | mlp | - | accuracy | 4 | 64 | 28754 | 1 | 0.6615 +/- 0.0000 |
| Roman-Empire | untied_resgcn | - | accuracy | 4 | 64 | 37074 | 1 | 0.8034 +/- 0.0000 |
| Roman-Empire | weight_tied_resgcn | - | accuracy | 4 | 64 | 24594 | 1 | 0.7963 +/- 0.0000 |

The table is aggregated from successful raw run records. Standard deviation is the sample standard deviation; it is 0 for a single run. Test metrics were not used for model or hyperparameter selection.
