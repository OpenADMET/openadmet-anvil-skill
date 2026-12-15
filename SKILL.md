---
name: openadmet-anvil
description: Design, write, and run OpenADMET Anvil workflows for ADMET/molecular property ML model training, and cut coordinated releases across the core OpenADMET software repositories. Use when the user asks to train a model, write an Anvil recipe, set up a property prediction pipeline, benchmark model architectures, or cut releases of OpenADMET software. Covers sklearn and deep learning workflows, single-task and multitask, ensemble and single-model configurations, and multi-repo GitHub releases.
allowed-tools: WebFetch(https://raw.githubusercontent.com/OpenADMET/*)
---

# OpenADMET Anvil Workflow Skill

The Anvil workflow is OpenADMET's YAML-driven ML pipeline for training molecular property prediction models. A **recipe** (YAML file) declaratively specifies data, featurization, splitting, model, training, and evaluation. Running `openadmet anvil --recipe-path recipe.yaml` trains and evaluates the model, writing outputs to a timestamped directory.

**Supporting reference files** — read these when needed rather than guessing:
- [`dl_hyperparameters.md`](dl_hyperparameters.md) — All ChemPropModel / LightningTrainer params and canonical optimus-prime values
- [`fine_tuning.md`](fine_tuning.md) — `param_path`/`serial_path` and `from_foundation` fine-tuning
- [`production_models.md`](production_models.md) — No-split training for deployment
- [`inference.md`](inference.md) — `openadmet predict` CLI and Python API
- [`model_comparison.md`](model_comparison.md) — Training multiple variants and `openadmet compare` (statistical tests)
- [`docker.md`](docker.md) — Running Anvil in the official Docker image (`ghcr.io/openadmet/openadmet-models:main`)
- [`releases.md`](releases.md) — Cutting coordinated GitHub releases across the core OpenADMET software stack (`openadmet-toolkit`, `data-catalogs`, `optimus-prime`, `openadmet-models`, `openadmet-demos`)

## Step 1 — Gather Requirements

Before writing any YAML, determine:

1. **Target property** — what are we predicting? (pIC50, logD, solubility, binary active/inactive, etc.)
2. **Task type** — regression or classification? single-task or multitask?
3. **Dataset** — path to CSV/Parquet, column names for SMILES and target(s), NaN handling needed?
4. **Split strategy** — random shuffle, scaffold, or structure-based?
5. **Model class** — tree-based/sklearn or deep learning (ChemProp)?
6. **Evaluation needs** — cross-validation, uncertainty quantification, ensemble?
7. **Compute** — CPU only, or GPU available?

Ask the user for anything unclear — wrong component choices cause hard-to-debug `ValueError`s at runtime.

## Step 2 — Choose Components

### Featurizers

| Type | YAML key | Use when |
|------|----------|----------|
| `FingerprintFeaturizer` | `fp_type: "ecfp:4"` | Fast baseline with circular fingerprints |
| `DescriptorFeaturizer` | `descr_type: "desc2d"` | RDKit 2D physicochemical descriptors |
| `DescriptorFeaturizer` | `descr_type: "mordred"` | Mordred descriptors (larger; needs imputation) |
| `FeatureConcatenator` | combines featurizers | Best tree-model performance; concat desc2d + ecfp:4 |
| `ChemPropFeaturizer` | `params: {}` | Required for ChemPropModel / CheMeleon — no params |
| `NullFeaturizer` | `params: {}` | Pass-through for pairwise models (NePare) |

**Best practice for tree models**: `FeatureConcatenator` with `DescriptorFeaturizer` (desc2d) + `FingerprintFeaturizer` (ecfp:4).  
**Mordred**: always pair with `ImputeTransform` — produces NaN for some molecules.

### Models

**sklearn driver** (`driver: sklearn`, use `SKLearnBasicTrainer` or `SKLearnGridSearchTrainer`):

| Model | Type |
|-------|------|
| `LGBMRegressorModel` / `LGBMClassifierModel` | regression / classification |
| `RFRegressorModel` / `RFClassifierModel` | regression / classification |
| `XGBRegressorModel` / `XGBClassifierModel` | regression / classification |
| `CatBoostRegressorModel` / `CatBoostClassifierModel` | regression / classification |
| `SVMRegressorModel` / `SVMClassifierModel` | regression / classification |
| `TabPFNRegressorModel` / `TabPFNClassifierModel` | regression / classification |

**lightning driver** (`driver: pytorch`, use `LightningTrainer`):

| Model | Type | Notes |
|-------|------|-------|
| `ChemPropModel` | regression or classification | MPNN; `n_tasks` = len(target_cols) |
| `NeuralPairwiseRegressorModel` | regression | NePare; use `NullFeaturizer` |

### Splitters

| Type | Use when |
|------|----------|
| `ShuffleSplitter` | Quick experiments, random splits |
| `ScaffoldSplitter` | Rigorous evaluation; Bemis-Murcko scaffold-based |
| `MaxDissimilaritySplitter` | Structure-based; maximally diverse train/test |
| `PerimeterSplitter` | Perimeter-based structural split |
| `ClusterSplitter` | Cluster-based split |

All take `train_size`, `val_size`, `test_size` (floats summing to 1.0) and `random_state`.

### Trainers

| Type | Use with |
|------|----------|
| `SKLearnBasicTrainer` | sklearn models |
| `SKLearnGridSearchTrainer` | sklearn models; grid search over `param_grid` |
| `LightningTrainer` | lightning models; GPU/CPU; early stopping; W&B |

### Evaluators

**Regression:** `RegressionMetrics`, `RegressionPlots`, `SKLearnRepeatedKFoldCrossValidation`, `PytorchLightningRepeatedKFoldCrossValidation`  
**Classification:** `ClassificationMetrics`, `ClassificationPlots`  
**Uncertainty (ensemble only):** `UncertaintyMetrics`, `UncertaintyPlots`

### Ensemble & Transform

`CommitteeRegressor` — trains `n_models` independent models; calibrates uncertainty on val set. Requires `val_size > 0`. Cannot combine with CV evaluators.

`ImputeTransform` — imputes missing descriptor values (`strategy: mean/median`). Required with Mordred. **Not supported in DL workflow.**

## Step 3 — Apply Compatibility Rules

Enforced at workflow instantiation — violations raise `ValueError` before training:

1. **val_size**: `val_size > 0` required for ensemble; `val_size: 0.0` required for single-model sklearn
2. **Driver matching**: sklearn models → sklearn trainers; DL models → `LightningTrainer`
3. **n_tasks**: `ChemPropModel.n_tasks` must equal `len(target_cols)`
4. **Ensemble + CV**: mutually exclusive — pick one
5. **No transform in DL**: `transform` not supported in `AnvilDeepLearningWorkflow`
6. **Fine-tuning paths**: `param_path`/`serial_path` must be a pair; both paths must exist on disk
7. **Ensemble path count**: `param_paths`/`serial_paths` must each have exactly `n_models` entries

## Step 3b — Fill Out Metadata

| Field | Type | Required | Notes |
|-------|------|----------|-------|
| `version` | `"v1"` | yes | Only valid value |
| `name` | string | yes | Slug-style model identifier; no spaces |
| `build_number` | int ≥ 0 | yes | Start at `0`, increment each retrain |
| `description` | string | yes | What the model predicts and why |
| `tag` | string | yes | **Drives every inference output column name** |
| `authors` | string | yes | Full name(s) |
| `email` | EmailStr | yes | Must be a valid email format |
| `driver` | `"sklearn"` / `"pytorch"` | no (default `"sklearn"`) | Keep consistent with trainer |
| `biotargets` | list[str] | yes | Standard nomenclature, uppercase (e.g. `CYP3A4`) |
| `tags` | list[str] | yes | Always include `"openadmet"` |

### `tag` — the most important field

`tag` is baked into every inference output column: `OADMET_PRED_{tag}_{taskname}`, `OADMET_STD_{tag}_{taskname}`.

- Lowercase kebab-case: `openadmet-cyp3a4-chembl`, not `OpenADMET CYP3A4`
- **Must be unique across models run together** — duplicate tags raise `ValueError` in `predict`
- Convention: `{org}-{target}-{dataset}`, e.g. `openadmet-cyp3a4-chembl34`
- Can be overridden at training time: `openadmet anvil --tag my-override-tag`

## Step 4 — Write the Recipe

Four top-level keys: `metadata`, `data`, `procedure`, `report`. Use `{{ANVIL_DIR}}` for paths relative to the recipe file.

### sklearn regression (default starting point)

```yaml
metadata:
  version: v1
  name: lgbm-cyp3a4-pchembl
  build_number: 0
  description: "LightGBM regression for CYP3A4 pChEMBL"
  tag: openadmet-cyp3a4-chembl34
  authors: "Your Name"
  email: your.email@example.com
  driver: sklearn
  biotargets: [CYP3A4]
  tags: [openadmet, lgbm, regression]

data:
  type: intake
  resource: "{{ANVIL_DIR}}/my_data.csv"
  input_col: OPENADMET_SMILES
  target_cols: [my_target_column]
  dropna: true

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
        axes_labels: [True pAC50, Predicted pAC50]
        title: "True vs Predicted pAC50"
```

### Deep learning recipe (CheMeleon, single-task)

> Before filling in DL values, read [`dl_hyperparameters.md`](dl_hyperparameters.md) and fetch the current canonical recipe from optimus-prime. **Do not guess hyperparameter values.**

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
      n_tasks: 1
      from_foundation: chemeleon
      # remaining params: copy from optimus-prime canonical recipe (see dl_hyperparameters.md)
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
      # remaining params: copy from optimus-prime canonical recipe (see dl_hyperparameters.md)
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

### Other common snippets

```yaml
# Ensemble with uncertainty
procedure:
  ensemble:
    type: CommitteeRegressor
    n_models: 5
    calibration_method: isotonic-regression
  split:
    type: ShuffleSplitter
    params: {val_size: 0.1, train_size: 0.7, test_size: 0.2, random_state: 42}
report:
  eval:
    - type: UncertaintyMetrics
      params: {bins: 100, resolution: 99, scaled: true}
    - type: UncertaintyPlots
      params: {}
```

```yaml
# Mordred with imputation
procedure:
  feat:
    type: DescriptorFeaturizer
    params: {descr_type: "mordred"}
  transform:
    type: ImputeTransform
    params: {strategy: mean}
```

```yaml
# Grid search
procedure:
  train:
    type: SKLearnGridSearchTrainer
    params:
      param_grid:
        n_estimators: [200, 500]
        alpha: [0.001, 0.005]
```

```yaml
# Pre-split data (train_resource / test_resource)
data:
  type: intake
  train_resource: "{{ANVIL_DIR}}/train.csv"
  test_resource: "{{ANVIL_DIR}}/test.csv"
  val_resource: "{{ANVIL_DIR}}/val.csv"   # optional
  input_col: OPENADMET_SMILES
  target_cols: [my_target_column]
  dropna: true
```

## Step 5 — Run the Workflow

```bash
openadmet anvil \
  --recipe-path /path/to/recipe.yaml \
  --output-dir anvil_training \
  --tag my-experiment-tag
```

```python
from openadmet.models.anvil.specification import AnvilSpecification
spec = AnvilSpecification.from_recipe("recipe.yaml")
spec.run(output_dir="anvil_training", tag="my-experiment-tag")
```

Output contains: `anvil_recipe.yaml`, `recipe_components/`, `data/`, model files, eval reports.

For inference on new molecules → read [`inference.md`](inference.md).  
For production (no-split) models → read [`production_models.md`](production_models.md).  
For fine-tuning from a prior run → read [`fine_tuning.md`](fine_tuning.md).  
For comparing multiple models → read [`model_comparison.md`](model_comparison.md).  
For cutting releases of OpenADMET software → read [`releases.md`](releases.md).

## Common Mistakes

- **val_size mismatch**: `val_size: 0.0` for single-model sklearn; `val_size > 0` for ensemble or DL
- **Wrong trainer**: sklearn → `SKLearnBasicTrainer`; DL → `LightningTrainer`
- **n_tasks mismatch**: `ChemPropModel.n_tasks` must equal `len(target_cols)`
- **Ensemble + CV**: mutually exclusive — pick one
- **Mordred without imputation**: always add `ImputeTransform`
- **transform in DL**: not supported in `AnvilDeepLearningWorkflow`
- **Missing `{{ANVIL_DIR}}`**: relative paths must use this prefix; absolute paths and S3 URIs are fine without it
- **driver field**: informational only — actual driver determined by trainer type; keep them consistent
