# Production (No-Split) Models

A **no-split model** trains on 100% of available data with no held-out test set. Standard final step before deployment: validate with a split recipe first, then retrain on all data to maximise chemical space coverage.

## How it works

Setting `train_size: 1.0, val_size: 0.0, test_size: 0.0`:
- All data goes to `X_train`; `X_val = X_test = None`
- Prediction and evaluation blocks are skipped entirely
- DL: `LightningTrainer` automatically switches monitored metric to `train_loss`
- Logs expected warning: *"val_size and test_size are both 0.0. You are training a no-split model!"*

## Constraints

- **Ensemble incompatible** — `CommitteeRegressor` requires `val_size > 0` for uncertainty calibration
- **Early stopping unavailable** without a val set — disable it or accept training to `max_epochs`
- **`report.eval` still required by schema** — include a minimal valid entry; evaluators will not run

## Two-stage workflow

```
Stage 1 — Validate (split recipe)          Stage 2 — Production (no-split)
─────────────────────────────────          ────────────────────────────────
train_size: 0.8                            train_size: 1.0
val_size: 0.0  (or 0.1 for DL)            val_size: 0.0
test_size: 0.2                             test_size: 0.0
─────────────────────────────────          ────────────────────────────────
Generates: metrics, plots, CV report       Generates: model only (no eval output)
Use to: confirm hyperparams, check R²      Use to: deploy for compound scoring
```

Only proceed to Stage 2 once Stage 1 metrics are satisfactory.

## sklearn no-split recipe

```yaml
procedure:
  feat:
    type: FeatureConcatenator
    params:
      featurizers:
        DescriptorFeaturizer:
          descr_type: "desc2d"
        FingerprintFeaturizer:
          fp_type: "ecfp:4"
  model:
    type: LGBMRegressorModel
    params:
      alpha: 0.005
      learning_rate: 0.05
      n_estimators: 500
  split:
    type: ShuffleSplitter
    params:
      random_state: 42
      train_size: 1.0
      val_size: 0.0
      test_size: 0.0
  train:
    type: SKLearnBasicTrainer

report:
  eval:
    - type: RegressionMetrics   # required by schema; will not run with no test set
      params: {}
```

## Deep learning no-split recipe

Without a val set there is no early stopping signal. Set `max_epochs` based on the convergence epoch from Stage 1 — check `<output_dir>/logs/model/version_0/metrics.csv` for the epoch at which `val_loss` stopped improving.

For DL hyperparameter values, fetch the canonical recipe from optimus-prime (see [`dl_hyperparameters.md`](dl_hyperparameters.md)).

```yaml
procedure:
  feat:
    type: ChemPropFeaturizer
    params: {}

  model:
    type: ChemPropModel
    params:
      n_tasks: 1
      from_foundation: chemeleon
      # remaining params: copy from optimus-prime canonical recipe (see dl_hyperparameters.md)

  split:
    type: ShuffleSplitter
    params:
      random_state: 42
      train_size: 1.0
      val_size: 0.0
      test_size: 0.0

  train:
    type: LightningTrainer
    params:
      accelerator: gpu
      max_epochs: 50          # set based on Stage 1 convergence epoch
      early_stopping: false   # cannot early-stop without a val set
      monitor_metric: train_loss
      use_wandb: false

report:
  eval:
    - type: RegressionMetrics
      params: {}
```

## Pre-split external data

Both `train_resource` and `test_resource` are required by schema even when a test split is not wanted. Workaround: supply the training file as both `train_resource` and `test_resource`, then ignore evaluation output. The single-resource no-split recipe above is cleaner for true production use.
