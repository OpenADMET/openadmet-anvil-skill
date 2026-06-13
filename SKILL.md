---
name: openadmet-anvil
description: Design, write, and run OpenADMET Anvil workflows for ADMET/molecular property ML model training. Use when the user asks to train a model, write an Anvil recipe, set up a property prediction pipeline, or benchmark model architectures. Covers sklearn and deep learning workflows, single-task and multitask, ensemble and single-model configurations.
---

# OpenADMET Anvil Workflow Skill

The Anvil workflow is OpenADMET's YAML-driven ML pipeline for training molecular property prediction models. A **recipe** (YAML file) declaratively specifies data, featurization, splitting, model, training, and evaluation. Running `openadmet anvil --recipe-path recipe.yaml` trains and evaluates the model, writing outputs to a timestamped directory.

## Step 1 — Gather Requirements

Before writing any YAML, determine:

1. **Target property** — what are we predicting? (pIC50, logD, solubility, binary active/inactive, etc.)
2. **Task type** — regression or classification? single-task or multitask?
3. **Dataset** — path to CSV/Parquet, column names for SMILES and target(s), does it need NaN handling?
4. **Split strategy** — random shuffle, scaffold, or structure-based?
5. **Model class** — tree-based/sklearn or deep learning (ChemProp)?
6. **Evaluation needs** — cross-validation, uncertainty quantification, ensemble?
7. **Compute** — CPU only, or GPU available?

Ask the user for anything unclear — wrong component choices cause hard-to-debug validation errors at runtime.

## Step 2 — Choose Components

### Featurizers

| Type | YAML key | Use when |
|------|----------|----------|
| `FingerprintFeaturizer` | `fp_type: "ecfp:4"` | Fast baseline with circular fingerprints |
| `DescriptorFeaturizer` | `descr_type: "desc2d"` | RDKit 2D physicochemical descriptors |
| `DescriptorFeaturizer` | `descr_type: "mordred"` | Mordred descriptors (larger, may need imputation) |
| `FeatureConcatenator` | combines featurizers | Best tree-model performance; concat desc2d + ecfp:4 |
| `ChemPropFeaturizer` | `params: {}` | Required for ChemPropModel / Chemeleon — no params |
| `NullFeaturizer` | `params: {}` | Pass-through for pairwise models (NePare) |

**Best practice for tree-based models**: use `FeatureConcatenator` with both `DescriptorFeaturizer` (desc2d) and `FingerprintFeaturizer` (ecfp:4).

**Mordred with tree models**: Mordred produces NaN values for some molecules — always pair with `ImputeTransform`.

### Models

**sklearn driver** (use `driver: sklearn` in metadata, `SKLearnBasicTrainer` or `SKLearnGridSearchTrainer`):

| Model | Type | Notes |
|-------|------|-------|
| `LGBMRegressorModel` | regression | Strong default; hyperparams: `alpha`, `learning_rate`, `n_estimators` |
| `LGBMClassifierModel` | classification | |
| `RFRegressorModel` | regression | `n_estimators`, `max_depth` |
| `RFClassifierModel` | classification | |
| `XGBRegressorModel` | regression | `alpha`, `learning_rate`, `n_estimators` |
| `XGBClassifierModel` | classification | |
| `CatBoostRegressorModel` | regression | |
| `CatBoostClassifierModel` | classification | |
| `SVMRegressorModel` | regression | |
| `SVMClassifierModel` | classification | |
| `TabPFNRegressorModel` / `TabPFNClassifierModel` | regression/classification | Tabular prior-data fitted network |

**lightning driver** (use `driver: pytorch` in metadata, `LightningTrainer`):

| Model | Type | Notes |
|-------|------|-------|
| `ChemPropModel` | regression or classification | Message-passing GNN; set `n_tasks` = number of target cols |
| `NeuralPairwiseRegressorModel` | regression | Pairwise neural regressor (NePare); use `NullFeaturizer` |

### Splitters

| Type | Use when |
|------|----------|
| `ShuffleSplitter` | Quick experiments, random splits |
| `ScaffoldSplitter` | Rigorous evaluation; Bemis-Murcko scaffold-based |
| `MaxDissimilaritySplitter` | Structure-based; maximally diverse train/test split |
| `PerimeterSplitter` | Perimeter-based structural split |
| `ClusterSplitter` | Cluster-based split |

All splitters take `train_size`, `test_size`, `val_size` (floats summing to 1.0), and `random_state`.

### Trainers

| Type | Use with | Notes |
|------|----------|-------|
| `SKLearnBasicTrainer` | sklearn models | Simple `.fit()` call |
| `SKLearnGridSearchTrainer` | sklearn models | Grid search over `param_grid`; param names must be valid model params |
| `LightningTrainer` | lightning models | `accelerator: gpu` or `cpu`; supports early stopping, wandb |

### Evaluators

**Regression:**
- `RegressionMetrics` — RMSE, MAE, R², Pearson r; always include
- `RegressionPlots` — true vs predicted scatter; set `axes_labels`, `title`; optionally `min_val`, `max_val`, `pXC50: true`

**Classification:**
- `ClassificationMetrics` — AUROC, AUPRC, accuracy, F1
- `ClassificationPlots` — ROC/PR curves

**Cross-validation (cannot be combined with ensemble):**
- `SKLearnRepeatedKFoldCrossValidation` — for sklearn models; `n_splits`, `n_repeats`
- `PytorchLightningRepeatedKFoldCrossValidation` — for lightning models

**Uncertainty:**
- `UncertaintyMetrics` — calibration metrics; requires ensemble
- `UncertaintyPlots` — calibration plots; requires ensemble

### Ensemble (optional)

`CommitteeRegressor` — trains `n_models` independent models with different seeds; optionally with bagging (`use_bagging: true`); calibrates uncertainty on the val set.

**Ensemble rules:**
- Requires `val_size > 0` in the splitter (for calibration)
- Cannot be combined with cross-validation evaluators
- Supported calibration methods: `isotonic-regression`, `scaling-factor`, or `null`

### Transform (optional)

`ImputeTransform` — sklearn imputer for missing descriptor values. Use `strategy: mean` (or `median`, `most_frequent`). Required when using Mordred descriptors.

## Step 3 — Apply Compatibility Rules

These rules are enforced at workflow instantiation — violating them raises `ValueError` before any training occurs:

1. **val_size rule**: `val_size > 0` required if using ensemble; `val_size: 0.0` required for single-model sklearn with no CV
2. **Driver matching**: sklearn models need sklearn trainers; lightning models need `LightningTrainer`; the metadata `driver` field is informational only
3. **n_tasks**: ChemPropModel's `n_tasks` must equal the number of `target_cols`
4. **Ensemble + CV**: mutually exclusive — pick one or the other
5. **No transform in DL**: `transform` is not supported in the `AnvilDeepLearningWorkflow`
6. **Finetuning paths**: `param_path`/`serial_path` must be provided as a pair or not at all; paths must exist on disk
7. **Ensemble path count**: `param_paths`/`serial_paths` lists must each have `n_models` entries

## Step 3b — Fill Out Metadata

The `metadata` block is validated by Pydantic at load time. Every field is required unless a default is shown. Get the `tag` right before anything else — it stamps every downstream inference output column.

### Field reference

| Field | Type | Required | Notes |
|-------|------|----------|-------|
| `version` | `"v1"` | yes | Literal — only valid value is `"v1"` |
| `name` | string | yes | Slug-style model identifier; no spaces |
| `build_number` | int ≥ 0 | yes | Version counter; start at `0`, increment each retrain |
| `description` | string | yes | Free-text description of what the model predicts and why |
| `tag` | string | yes | **Primary identifier — appears in every inference output column** |
| `authors` | string | yes | Full name(s) of recipe author(s) |
| `email` | EmailStr | yes | Validated email address — must be a real email format |
| `driver` | `"sklearn"` / `"pytorch"` | no (default `"sklearn"`) | Informational; keep consistent with the trainer |
| `biotargets` | list[str] | yes | Biological target(s); use standard nomenclature |
| `tags` | list[str] | yes | Searchable tags; always include `"openadmet"` |

### `tag` — the most important field

`tag` is baked into every column the model writes at inference time:

```
OADMET_PRED_{tag}_{taskname}
OADMET_STD_{tag}_{taskname}
OADMET_{AQ_FXN}_{tag}_{taskname}
```

**Rules for `tag`:**

- Use lowercase kebab-case: `openadmet-cyp3a4-chembl`, not `OpenADMET CYP3A4 ChEMBL`
- Include the biotarget and dataset/version so columns are self-describing in downstream CSVs
- Must be **unique across any models you intend to run together** — if two models share a tag, `predict` will raise `ValueError: Output file already contains a '{predictions_tag}' column`
- Can be overridden at training time with `openadmet anvil --tag my-override-tag` without editing the recipe (useful for experiment tracking)
- Convention from optimus-prime runs: `{org}-{target}-{dataset}` e.g. `openadmet-cyp3a4-chembl`, `openadmet-pxr-chembl`

### `name` vs `tag`

| | `name` | `tag` |
|-|--------|-------|
| Purpose | Human-readable model identity | Machine-readable output column prefix |
| Format | slug, e.g. `lgbm_cyp3a4_pchembl` | kebab-case, e.g. `openadmet-cyp3a4-chembl` |
| Where used | Recipe filenames, logs, provenance | Inference output columns, eval reports |
| Must be unique? | Recommended | **Required if running multiple models together** |

### `build_number` — versioning convention

Start at `0`. Increment by 1 each time you retrain the same model concept (new data, changed hyperparameters, different split). Keep a record of what changed with each build — the recipe is saved to `anvil_recipe.yaml` in the output directory, providing automatic provenance.

```yaml
# First training run
build_number: 0

# After adding 500 new compounds and retraining
build_number: 1

# After switching from ShuffleSplitter to ScaffoldSplitter
build_number: 2
```

### `driver` — keep it consistent with the trainer

`driver` is informational and not used to select the workflow class (the trainer type does that), but inconsistency causes confusion when reading recipes:

| Trainer | Correct `driver` value |
|---------|----------------------|
| `SKLearnBasicTrainer` | `sklearn` |
| `SKLearnGridSearchTrainer` | `sklearn` |
| `LightningTrainer` | `pytorch` |

### `biotargets` vs `tags`

- **`biotargets`**: Biological targets the model is trained on. Use standard gene/protein nomenclature in uppercase: `CYP3A4`, `HERG`, `PXR`, `BSEP`. For multitask models, list all targets.
- **`tags`**: Searchable metadata. Always include `"openadmet"`. Add the model architecture, endpoint type, data source, or any other useful labels.

### Complete annotated example

```yaml
metadata:
  version: v1                          # always "v1"

  name: lgbm_cyp3a4_pchembl            # slug: {model}_{target}_{endpoint}
  build_number: 0                      # increment on retrain

  description: >
    LightGBM regression model predicting CYP3A4 inhibition (pChEMBL)
    trained on ChEMBL 34 data with ECFP4 + RDKit 2D descriptor features.
    Scaffold split, 5×5 repeated k-fold cross-validation.

  tag: openadmet-cyp3a4-chembl34       # kebab-case; unique per model; drives output column names
                                       # → OADMET_PRED_openadmet-cyp3a4-chembl34_pchembl_value_mean

  authors: "Jane Smith"                # or "Jane Smith, John Doe"
  email: jane.smith@example.com        # must be a valid email (EmailStr validated)

  driver: sklearn                      # "sklearn" or "pytorch"; match your trainer type

  biotargets:
    - CYP3A4                           # uppercase standard nomenclature

  tags:
    - openadmet                        # always include
    - lgbm                             # model architecture
    - pchembl                          # endpoint type
    - chembl34                         # data source/version
    - regression                       # task type
```

### Multitask example

```yaml
metadata:
  version: v1
  name: chemprop_cyp_mt_pchembl
  build_number: 0
  description: >
    ChemProp multitask regression model predicting pChEMBL for
    CYP3A4, CYP2D6, CYP2C9, and CYP1A2 simultaneously.
  tag: openadmet-cyp-mt-chembl34       # all four targets share one tag prefix
  authors: "Jane Smith"
  email: jane.smith@example.com
  driver: pytorch
  biotargets:
    - CYP3A4
    - CYP2D6
    - CYP2C9
    - CYP1A2
  tags:
    - openadmet
    - chemprop
    - multitask
    - pchembl
    - chembl34
```

## Step 4 — Write the Recipe

The recipe is a single YAML file with four top-level keys: `metadata`, `data`, `procedure`, `report`.

Use `{{ANVIL_DIR}}` as a template variable for paths relative to the recipe file — it is automatically resolved to the recipe's parent directory at load time.

```yaml
# ----- METADATA -----
metadata:
  version: v1
  name: my-model-name          # slug-style identifier
  build_number: 0
  description: "Short description of what this model does"
  tag: openadmet-target-method  # used to identify outputs; override with --tag at CLI
  authors: "Your Name"
  email: your.email@example.com
  driver: sklearn               # "sklearn" for tree/classical, "pytorch" for DL
  biotargets:
    - TargetName
  tags:
    - openadmet
    - custom-tag

# ----- DATA -----
data:
  type: intake
  resource: "{{ANVIL_DIR}}/my_data.csv"   # CSV or Parquet; can be S3 URI
  input_col: OPENADMET_SMILES             # column with SMILES strings
  target_cols:
    - my_target_column                    # list even for single-task
  dropna: true                            # drop rows with NaN in input/target cols

# For pre-split data, use train_resource/test_resource instead of resource:
# data:
#   type: intake
#   train_resource: "{{ANVIL_DIR}}/train.csv"
#   test_resource: "{{ANVIL_DIR}}/test.csv"
#   val_resource: "{{ANVIL_DIR}}/val.csv"   # optional
#   input_col: OPENADMET_SMILES
#   target_cols: [my_target_column]
#   dropna: true

# ----- PROCEDURE -----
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
      train_size: 0.8
      val_size: 0.0     # 0.0 for single-model sklearn; >0 required for ensemble or DL with val
      test_size: 0.2

  train:
    type: SKLearnBasicTrainer

# ----- REPORT -----
report:
  eval:
    - type: RegressionMetrics
      params: {}
    - type: SKLearnRepeatedKFoldCrossValidation
      params:
        axes_labels:
          - True pAC50
          - Predicted pAC50
        min_val: 3
        max_val: 10
        pXC50: true
        n_splits: 5
        n_repeats: 5
        title: "True vs Predicted pAC50 on test set"
```

## Step 5 — Run the Workflow

**CLI (recommended):**
```bash
openadmet anvil \
  --recipe-path /path/to/recipe.yaml \
  --output-dir anvil_training \
  --tag my-experiment-tag   # optional; overrides metadata.tag
```

**Python API:**
```python
from openadmet.models.anvil.specification import AnvilSpecification

spec = AnvilSpecification.from_recipe("recipe.yaml")
spec.run(output_dir="anvil_training", tag="my-experiment-tag")
```

The workflow creates a timestamped output directory (e.g. `anvil_training_2025-06-13_a1b2c3`) containing:
- `anvil_recipe.yaml` — full provenance recipe
- `recipe_components/` — split out metadata/data/procedure/eval YAMLs
- `data/` — CSV and zarr files for each split
- Model serialization files (JSON params + pickle/checkpoint)
- Evaluation reports (JSON metrics, PNG plots)

## Canonical Recipe Patterns

### Tree-based Regression (sklearn, single-task)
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
    type: LGBMRegressorModel   # or RFRegressorModel, XGBRegressorModel
    params:
      alpha: 0.005
      learning_rate: 0.05
      n_estimators: 500
  split:
    type: ShuffleSplitter
    params:
      random_state: 42
      train_size: 0.8
      val_size: 0.0
      test_size: 0.2
  train:
    type: SKLearnBasicTrainer
report:
  eval:
    - type: RegressionMetrics
      params: {}
    - type: SKLearnRepeatedKFoldCrossValidation
      params:
        n_splits: 5
        n_repeats: 5
        pXC50: true
        min_val: 3
        max_val: 10
        axes_labels: [True pAC50, Predicted pAC50]
        title: "True vs Predicted pAC50"
```

### Deep Learning Regression (ChemProp + CheMeleon, single-task, GPU)

> **Before filling in model and trainer values**: read the canonical recipe from optimus-prime — see the [Canonical Hyperparameter Reference](#canonical-hyperparameter-reference--read-from-optimus-prime) section. Copy `model.params` and `train.params` verbatim from `canonical_recipes/single_task/chemeleon/chemeleon.yaml`.

```yaml
metadata:
  driver: pytorch
procedure:
  feat:
    type: ChemPropFeaturizer
    params: {}
  model:
    type: ChemPropModel
    params:
      n_tasks: 1               # must equal len(target_cols)
      from_foundation: chemeleon  # default: use CheMeleon pre-trained MPNN encoder
      # remaining params: copy from canonical_recipes/single_task/chemeleon/chemeleon.yaml
  split:
    type: ShuffleSplitter
    params:
      random_state: 42
      train_size: 0.7
      val_size: 0.1            # required for DL with early stopping
      test_size: 0.2
  train:
    type: LightningTrainer
    params:
      accelerator: gpu         # use "cpu" if no GPU
      # remaining params: copy from canonical_recipes/single_task/chemeleon/chemeleon.yaml
report:
  eval:
    - type: RegressionMetrics
      params: {}
    - type: PytorchLightningRepeatedKFoldCrossValidation
      params:
        n_splits: 5
        n_repeats: 5
        pXC50: true
        random_state: 42
        axes_labels: [True pAC50, Predicted pAC50]
        title: "True vs Predicted pAC50"
```

## Deep Learning Hyperparameters

This section covers all knobs available for `ChemPropModel` and `LightningTrainer`. For battle-tested starting points, **always check the canonical recipes in the [optimus-prime repository](https://github.com/OpenADMET/optimus-prime)** (`canonical_recipes/single_task/` and `canonical_recipes/multitask/`) — these are the validated configurations used in production.

### ChemPropModel — Architecture Parameters

| Parameter | Default | Options / Notes |
|-----------|---------|-----------------|
| `n_tasks` | `1` | Number of prediction targets — **must equal `len(target_cols)`** |
| `messages` | `"bond"` | `"bond"` (D-MPNN, recommended) or `"atom"` (A-MPNN) |
| `aggregation` | `"norm"` | `"norm"` or `"mean"` — how atom embeddings are pooled to molecule |
| `depth` | `3` | Message passing steps. Optimus-prime uses `4`; range 2–6 |
| `message_hidden_dim` | `300` | MPNN hidden size. Optimus-prime uses `2048` for DL-scale models |
| `ffn_hidden_dim` | `300` | FFN hidden size. Optimus-prime uses `1024` |
| `ffn_num_layers` | `1` | Number of FFN layers. Optimus-prime uses `4` |
| `dropout` | `0.0` | Applied in both MPNN and FFN. Optimus-prime uses `0.2` |
| `batch_norm` | `False` | Batch normalisation after aggregation. Optimus-prime uses `True` |
| `normalized_targets` | `True` | Standardise targets before training; predictions are unscaled automatically |
| `from_foundation` | `null` | `"chemeleon"` to initialise MPNN weights from the CheMeleon foundation model (downloads `~/.chemprop/chemeleon_mp.pt` on first use); or a local path to a `.pt` file. **Overrides `depth`, `message_hidden_dim`, `messages`, and `aggregation`** |

**Recommended architecture — read values from optimus-prime:**

Do not hardcode values here. Before writing model params, read the canonical recipe from optimus-prime (see [Canonical Hyperparameter Reference](#canonical-hyperparameter-reference--read-from-optimus-prime) below). The parameter keys to populate are:

```yaml
model:
  type: ChemPropModel
  params:
    n_tasks: <from your recipe>
    from_foundation: chemeleon  # default — overrides depth/message_hidden_dim/messages/aggregation
    ffn_hidden_dim: <from optimus-prime>
    ffn_num_layers: <from optimus-prime>
    dropout: <from optimus-prime>
    batch_norm: <from optimus-prime>
```

**Training from scratch (no foundation model) — read values from optimus-prime:**

```yaml
model:
  type: ChemPropModel
  params:
    n_tasks: <from your recipe>
    messages: bond
    depth: <from optimus-prime>
    message_hidden_dim: <from optimus-prime>
    ffn_hidden_dim: <from optimus-prime>
    ffn_num_layers: <from optimus-prime>
    dropout: <from optimus-prime>
    batch_norm: <from optimus-prime>
```

**Lightweight / CPU-friendly configuration:**
```yaml
model:
  type: ChemPropModel
  params:
    n_tasks: 1
    messages: bond
    depth: 3
    message_hidden_dim: 300
    ffn_hidden_dim: 300
    ffn_num_layers: 2
    dropout: 0.0
    batch_norm: false
```

### ChemPropModel — Learning Rate Parameters

`ChemPropModel` uses a **global / component-override** pattern. Set `max_lr` as the master learning rate; MPNN and FFN components inherit it unless explicitly overridden.

| Parameter | Default | Notes |
|-----------|---------|-------|
| `max_lr` | `1e-3` | Master peak learning rate for both MPNN and FFN |
| `init_lr` | `max_lr × 0.1` | Starting LR (Noam warm-up from here to `max_lr`) |
| `final_lr` | `max_lr × 0.01` | Minimum LR at end of training |
| `mpnn_lr` | `max_lr` | Override peak LR for the MPNN component only |
| `ffn_lr` | `max_lr` | Override peak LR for the FFN component only |
| `weight_decay` | `0.0` | Global AdamW weight decay |
| `mpnn_weight_decay` | `weight_decay` | Override weight decay for MPNN only |
| `ffn_weight_decay` | `weight_decay` | Override weight decay for FFN only |
| `scheduler` | `"noam"` | `"noam"` (warm-up + exponential decay) or `"plateau"` (reduce on plateau) |
| `warmup_epochs` | `2` | Noam only — epochs to ramp LR from `init_lr` to `max_lr` |
| `reduce_lr_factor` | `0.1` | Plateau only — multiplicative reduction factor |
| `reduce_lr_patience` | `10` | Plateau only — epochs without improvement before reducing LR |

**Noam scheduler** (default, recommended): LR ramps up linearly over `warmup_epochs`, then decays exponentially to `final_lr`. Works well without tuning.

**Plateau scheduler** example — useful when training dynamics are irregular:
```yaml
model:
  type: ChemPropModel
  params:
    scheduler: plateau
    max_lr: 1.0e-3
    final_lr: 1.0e-5
    reduce_lr_factor: 0.5
    reduce_lr_patience: 5
    # do NOT set warmup_epochs with plateau
```

**Differential LR for fine-tuning** (freeze MPNN, train FFN faster):
```yaml
model:
  type: ChemPropModel
  params:
    from_foundation: chemeleon
    mpnn_lr: 1.0e-5      # low LR for pre-trained MPNN
    ffn_lr: 1.0e-3       # higher LR for freshly initialised FFN
    mpnn_weight_decay: 0.0
    ffn_weight_decay: 1.0e-4
```

### LightningTrainer Parameters

| Parameter | Default | Notes |
|-----------|---------|-------|
| `accelerator` | `"gpu"` | `"gpu"`, `"cpu"`, `"mps"` (Apple), `"auto"` |
| `devices` | `1` | Number of GPUs; `-1` for all available |
| `max_epochs` | `20` | Optimus-prime uses `50`; pair with early stopping |
| `early_stopping` | `False` | Strongly recommended for production runs |
| `early_stopping_patience` | `10` | Epochs without improvement before stopping |
| `early_stopping_mode` | `"min"` | `"min"` for loss metrics, `"max"` for score metrics |
| `early_stopping_min_delta` | `0.001` | Minimum improvement to reset patience counter |
| `monitor_metric` | (from model) | `"val_loss"` (default); `"train_loss"` if no val set |
| `gradient_clip_val` | `0.0` | Set to `1.0` or `5.0` to prevent gradient explosion |
| `precision` | `32` | `16` or `"bf16"` for mixed precision (faster on A100/H100) |
| `accumulate_grad_batches` | `1` | Simulate larger batch sizes without extra memory |
| `deterministic` | `False` | `True` for reproducibility (may reduce throughput) |
| `use_wandb` | `False` | Log to Weights & Biases; set `wandb_project` too |
| `wandb_project` | `"openadmet-testing"` | W&B project name |
| `fast_dev_run` | `False` | `True` runs one batch — use to verify recipe before full training |
| `limit_train_batches` | `1.0` | Float (fraction) or int (count) — useful for debugging |

**Production-grade trainer — read values from optimus-prime:**

Read `max_epochs` and early stopping settings from the canonical recipe (see [Canonical Hyperparameter Reference](#canonical-hyperparameter-reference--read-from-optimus-prime)). The structure is:

```yaml
train:
  type: LightningTrainer
  params:
    accelerator: gpu                        # or "cpu"/"mps"/"auto"
    max_epochs: <from optimus-prime>
    early_stopping: true
    early_stopping_patience: <from optimus-prime>
    early_stopping_mode: min
    early_stopping_min_delta: <from optimus-prime>
    monitor_metric: val_loss
    use_wandb: false
```

**Mixed precision training (GPU speedup ~2×):**
```yaml
train:
  type: LightningTrainer
  params:
    accelerator: gpu
    precision: 16        # or "bf16" on Ampere+ GPUs
    max_epochs: 50
    early_stopping: true
    early_stopping_patience: 10
```

**Debugging recipe before full run:**
```yaml
train:
  type: LightningTrainer
  params:
    accelerator: cpu
    fast_dev_run: true   # runs one batch only — fast smoke test
```

### Weight Freezing for Fine-tuning

When loading from a pre-trained model (`param_path` / `serial_path`), freeze parts of the network to stabilise training:

```yaml
procedure:
  model:
    type: ChemPropModel
    params:
      n_tasks: 1
      ffn_hidden_dim: 1024
      ffn_num_layers: 4
    param_path: "{{ANVIL_DIR}}/pretrained/model.json"
    serial_path: "{{ANVIL_DIR}}/pretrained/model.pth"
    freeze_weights:
      message_passing: true   # freeze MPNN — keep learned representations
      batch_norm: true
      ffn_layers: 0           # 0 = train all FFN layers; N = freeze first N layers
```

### Canonical Hyperparameter Reference — Read from optimus-prime

**Do not guess or invent DL hyperparameter values.** The source of truth is the [optimus-prime](https://github.com/OpenADMET/optimus-prime) repository. Before writing any DL recipe, read the relevant canonical file and copy the values directly — do not use values from memory or from this skill, as they may be stale.

| Scenario | File to read |
|----------|-------------|
| Single-task, CheMeleon (default) ⭐ | `canonical_recipes/single_task/chemeleon/chemeleon.yaml` |
| Multitask, CheMeleon ⭐ | `canonical_recipes/multitask/chemeleon/chemeleon.yaml` |
| Single-task, ChemProp from scratch | `canonical_recipes/single_task/chemprop/chemprop.yaml` |
| Multitask, ChemProp from scratch | `canonical_recipes/multitask/chemprop/chemprop.yaml` |

**At recipe-writing time:**
1. Check whether optimus-prime is cloned locally — it is typically at `../optimus-prime/` relative to `openadmet-toolkit` (full path: `/store/projects/OpenADMET/openadmet-toolkit/optimus-prime/`).
2. If available locally, use the Read tool to open the relevant YAML above and copy the `model.params` and `train.params` blocks verbatim.
3. If not available locally, fetch the raw file from `https://github.com/OpenADMET/optimus-prime` and copy from there.

This ensures the recipe always uses the currently validated production hyperparameters rather than whatever was current when this skill was written.

### Ensemble Regression with Uncertainty (sklearn)
```yaml
procedure:
  feat:
    type: FingerprintFeaturizer
    params:
      fp_type: "ecfp:4"
  model:
    type: LGBMRegressorModel
    params:
      alpha: 0.005
      learning_rate: 0.05
  ensemble:
    type: CommitteeRegressor
    n_models: 5
    calibration_method: isotonic-regression  # or scaling-factor
    use_bagging: false
  split:
    type: ShuffleSplitter
    params:
      random_state: 42
      train_size: 0.7
      val_size: 0.1            # required for ensemble calibration
      test_size: 0.2
  train:
    type: SKLearnBasicTrainer
report:
  eval:
    - type: RegressionMetrics
      params: {}
    - type: RegressionPlots
      params:
        axes_labels: [True pAC50, Predicted pAC50]
        pXC50: true
        min_val: 3
        max_val: 10
        title: "True vs Predicted pAC50"
    - type: UncertaintyMetrics
      params:
        bins: 100
        resolution: 99
        scaled: true
    - type: UncertaintyPlots
      params: {}
```

### Multitask Deep Learning (ChemProp, 4 CYP targets)
```yaml
data:
  target_cols:
    - OPENADMET_LOGAC50_cyp3a4
    - OPENADMET_LOGAC50_cyp2d6
    - OPENADMET_LOGAC50_cyp2c9
    - OPENADMET_LOGAC50_cyp1a2
  dropna: false   # multitask can tolerate partial NaN rows
procedure:
  model:
    type: ChemPropModel
    params:
      n_tasks: 4               # must match len(target_cols)
      messages: bond
      depth: 4
```

### Mordred Descriptors with Imputation (sklearn)
```yaml
procedure:
  feat:
    type: DescriptorFeaturizer
    params:
      descr_type: "mordred"
  transform:
    type: ImputeTransform
    params:
      strategy: mean
```

### Scaffold Split for Rigorous Evaluation
```yaml
procedure:
  split:
    type: ScaffoldSplitter  # or MaxDissimilaritySplitter
    params:
      random_state: 42
      train_size: 0.8
      val_size: 0.0
      test_size: 0.2
```

### Hyperparameter Tuning with Grid Search
```yaml
procedure:
  train:
    type: SKLearnGridSearchTrainer
    params:
      param_grid:
        n_estimators: [200, 500]
        alpha: [0.001, 0.005, 0.01]
        learning_rate: [0.05, 0.1]
```

## Fine-tuning

Fine-tuning initialises a model from previously trained weights before continuing training on a new dataset. There are **two distinct pathways** depending on what you are loading from.

### Pathway 1 — Load a full Anvil model (`param_path` / `serial_path`)

Use this when you have a previously trained Anvil model and want to adapt it to new data or a new target. The model is fully deserialised from the output directory of a prior training run and then trained further.

**Supported drivers:** `LightningTrainer` (DL) only. Sklearn workflows explicitly reject these fields — attempting to set them on an sklearn recipe raises `ValueError: Finetuning from serialized model is not supported in this workflow`.

**Where the files live** in a prior Anvil output directory:

```
anvil_training_2025-06-13_a1b2c3/
├── model.json        ← param_path  (architecture + hyperparameters)
├── model.pth         ← serial_path (trained weights)
└── recipe_components/
    └── ...
```

For ensemble outputs, each bootstrap has its own pair:
```
anvil_training_2025-06-13_a1b2c3/
├── bootstrap_0/
│   ├── model.json    ← param_paths[0]
│   └── model.pth     ← serial_paths[0]
├── bootstrap_1/
│   ├── model.json    ← param_paths[1]
│   └── model.pth     ← serial_paths[1]
└── ...
```

**Single model fine-tuning recipe:**

`param_path` and `serial_path` are placed directly under `model:`, at the same level as `type` and `params`. Paths are resolved relative to the recipe file if you use `{{ANVIL_DIR}}`.

```yaml
procedure:
  feat:
    type: ChemPropFeaturizer
    params: {}

  model:
    type: ChemPropModel
    param_path: "{{ANVIL_DIR}}/../base_model/model.json"   # path to prior model.json
    serial_path: "{{ANVIL_DIR}}/../base_model/model.pth"   # path to prior model.pth
    freeze_weights:                 # optional — omit to fine-tune all weights
      message_passing: true         # freeze MPNN encoder
      batch_norm: true              # freeze batch norm
      ffn_layers: 0                 # 0 = train all FFN layers; N = freeze first N
    params: {}                      # params are loaded from param_path; leave empty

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
      max_epochs: 20                # fewer epochs than training from scratch
      early_stopping: true
      early_stopping_patience: 5
      monitor_metric: val_loss
      use_wandb: false
```

**Ensemble fine-tuning recipe:**

For ensembles, `param_paths` and `serial_paths` (plural) go under `ensemble:`, not `model:`. `freeze_weights` still goes under `model:`.

```yaml
procedure:
  feat:
    type: ChemPropFeaturizer
    params: {}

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
    param_paths:                          # one entry per ensemble member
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
      val_size: 0.1                       # required for ensemble calibration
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

### Pathway 2 — Load a foundation model encoder (`from_foundation`)

Use this when you want to initialise the **MPNN message-passing encoder** from a pre-trained foundation model (CheMeleon or a custom `.pt` checkpoint), then train the FFN head from scratch on your dataset.

This is architecturally different from `param_path`/`serial_path`:
- Only the MPNN weights are loaded — the FFN is always randomly initialised
- `depth`, `message_hidden_dim`, `messages`, and `aggregation` are overridden by the foundation model's architecture; specifying them in `params` has no effect
- No `serial_path` is needed — the foundation model checkpoint contains only the encoder

```yaml
model:
  type: ChemPropModel
  params:
    n_tasks: 1
    from_foundation: chemeleon       # downloads ~/.chemprop/chemeleon_mp.pt on first use
    # from_foundation: /path/to/custom_encoder.pt   # or a local .pt file
    ffn_hidden_dim: 1024             # FFN is trained from scratch — specify freely
    ffn_num_layers: 4
    dropout: 0.2
    batch_norm: true
```

**CheMeleon downloads `~/.chemprop/chemeleon_mp.pt` from Zenodo on first use.** Subsequent runs use the cached file. Ensure network access on the first run or pre-download manually.

### `freeze_weights` options (ChemPropModel)

Controls which parts of the network are frozen when loading from `param_path`/`serial_path`. All three fields default to their most permissive values if omitted.

| Field | Type | Effect |
|-------|------|--------|
| `message_passing` | bool | `true` → freeze all MPNN layers (recommended when adapting to new target, keeps learned representations) |
| `batch_norm` | bool | `true` → freeze batch normalisation layers |
| `ffn_layers` | int | `0` → train all FFN layers; `N` → freeze first N layers of the FFN; max = `ffn_num_layers` |

Omitting `freeze_weights` entirely fine-tunes all weights.

**Common freezing strategies:**

| Goal | `message_passing` | `batch_norm` | `ffn_layers` |
|------|-------------------|--------------|--------------|
| Domain adaptation — small new dataset | `true` | `true` | `0` (retrain FFN only) |
| Task adaptation — related target, medium data | `true` | `false` | `0` |
| Full fine-tuning — large dataset, new task | `false` | `false` | `0` |
| Partial FFN freeze — prevent early layer catastrophic forgetting | `true` | `true` | `2` |

When freezing the MPNN, use a lower LR for the MPNN component and higher for the FFN via differential LR:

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

### Validation rules for fine-tuning paths

The `AnvilDeepLearningWorkflow` validator checks these before training starts:

- `param_path` and `serial_path` must be provided **as a pair or not at all** — providing only one raises `ValueError`
- Both paths must **exist on disk** — missing files raise `ValueError` with the missing path
- For ensemble: `param_paths` and `serial_paths` lists must have equal length, and equal `n_models`
- Sklearn models (`AnvilWorkflow`) reject `param_path`/`serial_path` entirely — use DL models for fine-tuning

### Metadata for fine-tuned models

Update the metadata to reflect the new model:

```yaml
metadata:
  name: chemprop_ache_finetuned_from_cyp3a4   # new name reflecting the base model
  build_number: 0                              # start at 0 for the fine-tuned lineage
  description: >
    ChemProp single-task model fine-tuned from a CYP3A4 base model
    (openadmet-cyp3a4-chembl34 build 2) on AChE pChEMBL data.
    MPNN frozen; FFN retrained from scratch.
  tag: openadmet-ache-finetuned-cyp3a4-base    # new unique tag — output columns must not clash
  driver: pytorch
```

Explicitly referencing the base model in `description` creates a provenance trail that is preserved in the output `anvil_recipe.yaml`.

## Step 6 — Run Inference on New Molecules

After training, use `openadmet predict` to score new compounds against a trained model directory.

### Output columns

For each model loaded, two columns are appended per task:
- `OADMET_PRED_<tag>_<taskname>` — predicted value
- `OADMET_STD_<tag>_<taskname>` — uncertainty (NaN for non-ensemble models)

`<tag>` comes from `metadata.tag` in the recipe (or `--tag` override at training time).

### CLI

```bash
# Single model, CSV input
openadmet predict \
  --input-path compounds.csv \
  --input-col OPENADMET_SMILES \
  --model-dir anvil_training_2025-06-13_a1b2c3 \
  --output-csv predictions.csv \
  --accelerator cpu   # or gpu

# Multiple models in one pass (columns are appended sequentially)
openadmet predict \
  --input-path compounds.csv \
  --input-col OPENADMET_SMILES \
  --model-dir model_a/ \
  --model-dir model_b/ \
  --output-csv predictions.csv
```

Accepted input formats: `.csv`, `.parquet`, `.sdf`. For SDF files, `--input-col` must match the SMILES property name.

### Python API

```python
from openadmet.models.inference.inference import predict

# Returns a DataFrame with prediction columns appended
df = predict(
    input_path="compounds.csv",   # or a pd.DataFrame, or .parquet/.sdf path
    input_col="OPENADMET_SMILES",
    model_dir="anvil_training_2025-06-13_a1b2c3",  # str, Path, or list of either
    write_csv=True,
    output_csv="predictions.csv",
    accelerator="cpu",            # "cpu" or "gpu"
)

# Load model manually for custom inference
from openadmet.models.inference.inference import load_anvil_model_and_metadata

model, feat, metadata, data_spec = load_anvil_model_and_metadata("anvil_training_2025-06-13_a1b2c3")
feat_data = feat.featurize(smiles_series)
X_feat = feat_data[0]
predictions = model.predict(X_feat)          # shape (n_molecules, n_tasks)
predictions, std = model.predict(X_feat, return_std=True)  # ensemble only
```

### Active Learning Acquisition Functions

When using ensemble models, pass acquisition functions to score compounds for active learning. These add extra columns `OADMET_<AQ_FXN>_<tag>_<taskname>`.

```bash
# Upper Confidence Bound — balances exploration and exploitation
openadmet predict \
  --input-path compounds.csv \
  --input-col OPENADMET_SMILES \
  --model-dir ensemble_model/ \
  --output-csv predictions.csv \
  --aq-fxn ucb --beta 1.5

# Expected Improvement — targets improvement over known best
openadmet predict \
  --model-dir ensemble_model/ \
  --input-path compounds.csv \
  --input-col OPENADMET_SMILES \
  --output-csv predictions.csv \
  --aq-fxn ei --best-y 8.2 --xi 0.01

# Probability of Improvement
openadmet predict \
  --model-dir ensemble_model/ \
  --input-path compounds.csv \
  --input-col OPENADMET_SMILES \
  --output-csv predictions.csv \
  --aq-fxn pi --best-y 8.2 --xi 0.01
```

**Python API with acquisition functions:**
```python
df = predict(
    input_path="compounds.csv",
    input_col="OPENADMET_SMILES",
    model_dir="ensemble_model/",
    aq_fxn_args={
        "ucb": {"beta": 1.5},
        # "ei": {"best_y": 8.2, "xi": 0.01},
        # "pi": {"best_y": 8.2, "xi": 0.01},
    },
)
```

| Function | Column suffix | Use when | Required args |
|----------|--------------|----------|---------------|
| `ucb` | `OADMET_UCB_...` | Exploration/exploitation balance | `--beta` (float, e.g. 1.5) |
| `ei` | `OADMET_EI_...` | Targeting improvement over best known | `--best-y`, `--xi` |
| `pi` | `OADMET_PI_...` | Probability of improvement over threshold | `--best-y`, `--xi` |

**Note:** acquisition functions require an ensemble model that returns `std`. They will silently produce NaN columns on non-ensemble models.

### Finding the Model Directory

The `model_dir` argument must point to the **timestamped output directory** created by `openadmet anvil`, not the recipe file. It must contain a `recipe_components/` subdirectory:

```
anvil_training_2025-06-13_a1b2c3/
├── recipe_components/
│   ├── metadata.yaml
│   ├── procedure.yaml
│   ├── data.yaml
│   └── eval.yaml
├── model.json          # single model
├── model.pkl           # single model
└── ...
```

For ensemble models, serialized submodels live in `bootstrap_0/`, `bootstrap_1/`, etc. — `load_anvil_model_and_metadata` discovers them automatically via glob.

## Production (No-Split) Models

A **no-split model** trains on 100% of available data with no held-out test set. This is the standard final step before deploying a model for compound scoring: first validate the approach with held-out splits and cross-validation, then retrain on all data to maximise coverage of chemical space.

### How it works internally

Setting `train_size: 1.0, val_size: 0.0, test_size: 0.0` triggers a specialised code path:

- `ShuffleSplitter` returns all data as `X_train` with `X_val = X_test = None`
- The workflow trains normally but skips the prediction and evaluation blocks entirely
- For DL models, `LightningTrainer` automatically switches the monitored metric from `val_loss` to `train_loss`
- The `SplitterBase` logs a warning: *"val_size and test_size are both 0.0. You are training a no-split model!"* — this is expected, not an error
- Model serialisation proceeds identically to a split run; the output directory has the same structure

### Constraints

- **Ensembles are incompatible** — `CommitteeRegressor` requires `val_size > 0` for uncertainty calibration and will raise `ValueError` at instantiation
- **sklearn single-model only enforces `val_size: 0.0`** — the `AnvilWorkflow` validator rejects any `val_size > 0` for non-ensemble sklearn models anyway, so no-split is always the correct setting there
- **Early stopping cannot be used** without a val set — for DL, disable it or accept that training runs to `max_epochs`
- **`report.eval` is still required by the schema** but none of the evaluators will run; include a minimal valid entry

### Recommended two-stage workflow

```
Stage 1 — Validate (with split recipe)          Stage 2 — Production (no-split recipe)
─────────────────────────────────────           ─────────────────────────────────────
train_size: 0.8                                 train_size: 1.0
val_size: 0.0  (or 0.1 for DL)                 val_size: 0.0
test_size: 0.2                                  test_size: 0.0
─────────────────────────────────────           ─────────────────────────────────────
Generates: metrics, plots, CV report            Generates: model only (no eval output)
Use to: confirm hyperparams, check R²/RMSE      Use to: deploy for compound scoring
```

Only proceed to Stage 2 once Stage 1 metrics are satisfactory.

### sklearn no-split recipe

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
      train_size: 1.0    # all data goes to training
      val_size: 0.0
      test_size: 0.0

  train:
    type: SKLearnBasicTrainer

report:
  eval:
    - type: RegressionMetrics   # required by schema; will not run with no test set
      params: {}
```

### Deep learning no-split recipe

Without a val set, there is no early stopping signal. Either set `max_epochs` to a value informed by your Stage 1 run (check the training curve in the CSV logs under `logs/`) or use `limit_train_batches` to control run time.

```yaml
procedure:
  feat:
    type: ChemPropFeaturizer
    params: {}

  model:
    type: ChemPropModel
    params:
      n_tasks: 1
      messages: bond
      depth: 4
      message_hidden_dim: 2048
      ffn_hidden_dim: 1024
      ffn_num_layers: 4
      dropout: 0.2
      batch_norm: true
      max_lr: 1.0e-3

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
      max_epochs: 50          # set based on convergence observed in Stage 1
      early_stopping: false   # cannot early-stop without a val set
      monitor_metric: train_loss   # trainer sets this automatically, but explicit is clearer
      use_wandb: false

report:
  eval:
    - type: RegressionMetrics
      params: {}
```

> **Tip:** Check `<output_dir>/logs/model/version_0/metrics.csv` from your Stage 1 run to find the epoch at which `val_loss` stopped improving. Use that epoch count as `max_epochs` in the production recipe.

### Using pre-split external data (train-only resource)

If your data pipeline already produced a curated training set with no test split, use `train_resource` + `test_resource` — but note that **both are required by the schema** even when you don't want a test set. Workaround: supply the training file as both `train_resource` and `test_resource`, then ignore the evaluation output.

The cleanest approach for true production use is the single-resource no-split recipe above.

## Common Mistakes to Avoid

- **val_size mismatch**: `val_size: 0.0` for single-model sklearn, `val_size > 0` for ensemble or DL val
- **Wrong trainer**: sklearn models need `SKLearnBasicTrainer`/`SKLearnGridSearchTrainer`; DL models need `LightningTrainer`
- **n_tasks mismatch**: `ChemPropModel.n_tasks` must equal the number of entries in `target_cols`
- **Ensemble + CV**: cannot use `SKLearnRepeatedKFoldCrossValidation` with an ensemble block — pick one
- **Mordred without imputation**: Mordred produces NaN values; always add `ImputeTransform` when using `descr_type: "mordred"`
- **transform in DL workflow**: `transform` is not supported in `AnvilDeepLearningWorkflow`; remove it when using `LightningTrainer`
- **Missing `{{ANVIL_DIR}}`**: data resource paths relative to the recipe must use `{{ANVIL_DIR}}/` prefix; absolute paths and S3 URIs are fine without it
- **driver field**: the `metadata.driver` field is informational — actual driver is determined by the trainer type; keep them consistent (`sklearn`/`pytorch`)
