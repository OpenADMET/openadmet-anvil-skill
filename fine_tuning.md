# Fine-Tuning Anvil Models

Fine-tuning initialises a model from previously trained weights before continuing training on new data. Two distinct pathways.

## Pathway 1 — Load a full Anvil model (`param_path` / `serial_path`)

**DL only.** Sklearn workflows reject these fields: `ValueError: Finetuning from serialized model is not supported in this workflow`.

Files in a prior Anvil output directory:
```
anvil_training_2025-06-13_a1b2c3/
├── model.json    ← param_path  (architecture + hyperparameters)
└── model.pth     ← serial_path (trained weights)
```

For ensemble outputs, each bootstrap has its own pair:
```
anvil_training_2025-06-13_a1b2c3/
├── bootstrap_0/model.json    ← param_paths[0]
├── bootstrap_0/model.pth     ← serial_paths[0]
├── bootstrap_1/model.json    ← param_paths[1]
└── bootstrap_1/model.pth     ← serial_paths[1]
```

### Single model fine-tuning

`param_path`/`serial_path` go under `model:` at the same level as `type` and `params`:

```yaml
procedure:
  feat:
    type: ChemPropFeaturizer
    params: {}

  model:
    type: ChemPropModel
    param_path: "{{ANVIL_DIR}}/../base_model/model.json"
    serial_path: "{{ANVIL_DIR}}/../base_model/model.pth"
    freeze_weights:
      message_passing: true   # freeze MPNN; omit freeze_weights to fine-tune all weights
      batch_norm: true
      ffn_layers: 0           # 0 = train all FFN; N = freeze first N layers
    params: {}                # loaded from param_path; leave empty

  split:
    type: ShuffleSplitter
    params:
      random_state: 42
      train_size: 0.7
      val_size: 0.1
      test_size: 0.2

  train:
    type: LightningTrainer
    params:
      accelerator: gpu
      max_epochs: 20          # fewer epochs than training from scratch
      early_stopping: true
      early_stopping_patience: 5
      monitor_metric: val_loss
      use_wandb: false
```

### Ensemble fine-tuning

`param_paths`/`serial_paths` (plural) go under `ensemble:`, not `model:`. `freeze_weights` stays under `model:`.

```yaml
procedure:
  model:
    type: ChemPropModel
    params: {}
    freeze_weights:
      message_passing: true
      batch_norm: false
      ffn_layers: 0

  ensemble:
    type: CommitteeRegressor
    n_models: 3
    calibration_method: isotonic-regression
    param_paths:
      - "{{ANVIL_DIR}}/../base/bootstrap_0/model.json"
      - "{{ANVIL_DIR}}/../base/bootstrap_1/model.json"
      - "{{ANVIL_DIR}}/../base/bootstrap_2/model.json"
    serial_paths:
      - "{{ANVIL_DIR}}/../base/bootstrap_0/model.pth"
      - "{{ANVIL_DIR}}/../base/bootstrap_1/model.pth"
      - "{{ANVIL_DIR}}/../base/bootstrap_2/model.pth"

  split:
    type: ShuffleSplitter
    params:
      random_state: 42
      train_size: 0.7
      val_size: 0.1           # required for ensemble calibration
      test_size: 0.2

  train:
    type: LightningTrainer
    params:
      accelerator: gpu
      max_epochs: 20
      early_stopping: true
      early_stopping_patience: 5
      monitor_metric: val_loss
      use_wandb: false
```

## Pathway 2 — Load a foundation model encoder (`from_foundation`)

Loads only the **MPNN encoder** weights; FFN is always randomly initialised.

- `depth`, `message_hidden_dim`, `messages`, `aggregation` are overridden by the foundation model — specifying them in `params` has no effect
- No `serial_path` needed

```yaml
model:
  type: ChemPropModel
  params:
    n_tasks: 1
    from_foundation: chemeleon        # downloads ~/.chemprop/chemeleon_mp.pt on first use
    # from_foundation: /path/to/custom_encoder.pt  # or local .pt checkpoint
    ffn_hidden_dim: 1024              # FFN trained from scratch — specify freely
    ffn_num_layers: 4
    dropout: 0.2
    batch_norm: true
```

**CheMeleon** downloads `~/.chemprop/chemeleon_mp.pt` from Zenodo on first use. Ensure network access on the first run or pre-download manually.

## Differential LR when fine-tuning with frozen MPNN

```yaml
model:
  type: ChemPropModel
  param_path: "{{ANVIL_DIR}}/../base/model.json"
  serial_path: "{{ANVIL_DIR}}/../base/model.pth"
  freeze_weights:
    message_passing: false    # unfreeze MPNN but use low LR
    batch_norm: false
    ffn_layers: 0
  params:
    mpnn_lr: 1.0e-5           # slow LR for pre-trained MPNN
    ffn_lr: 1.0e-3            # fast LR for FFN head
```

## `freeze_weights` reference

| Field | Type | Effect |
|-------|------|--------|
| `message_passing` | bool | `true` → freeze all MPNN layers |
| `batch_norm` | bool | `true` → freeze batch normalisation layers |
| `ffn_layers` | int | `0` = train all FFN; `N` = freeze first N layers |

Omitting `freeze_weights` entirely fine-tunes all weights.

## Validation rules

- `param_path` and `serial_path` must be provided **as a pair or not at all**
- Both paths must **exist on disk** — missing files raise `ValueError`
- For ensemble: `param_paths` and `serial_paths` must both have length = `n_models`
- Sklearn models reject `param_path`/`serial_path` entirely — fine-tuning is DL only

## Metadata for fine-tuned models

Update metadata to reflect the new model and trace the lineage:

```yaml
metadata:
  name: chemprop-ache-finetuned-from-cyp3a4
  build_number: 0
  description: >
    ChemProp single-task model fine-tuned from CYP3A4 base (openadmet-cyp3a4-chembl34
    build 2) on AChE pChEMBL data. MPNN frozen; FFN retrained from scratch.
  tag: openadmet-ache-finetuned-cyp3a4-base
  driver: pytorch
```

Referencing the base model in `description` creates a provenance trail preserved in the output `anvil_recipe.yaml`.
