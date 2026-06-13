# Training and Comparing Multiple Models

Anvil has a built-in comparison workflow (`openadmet compare`) that runs post-hoc statistical tests across multiple trained models using their cross-validation metrics. Use this to rigorously choose between architectures, featurizers, or split strategies.

## Workflow overview

```
1. Train each model variant with its own recipe
   └── each run produces cross_validation_metrics.json

2. Run openadmet compare on the output directories
   └── produces plots + optional PDF report with statistical tests
```

## Designing a fair comparison

A comparison is only meaningful if the differences in metrics are caused by the thing you changed, not by incidental differences in experimental setup. Before writing any recipes, decide what you are testing and lock everything else down.

### Vary one dimension at a time

| Comparison goal | What to vary | What to lock down |
|-----------------|-------------|-------------------|
| Model architecture | `procedure.model` | featurizer, splitter, CV params, dataset |
| Featurization | `procedure.feat` | model, splitter, CV params, dataset |
| Split strategy | `procedure.split` | model, featurizer, CV params, dataset |
| Sklearn vs DL | `procedure.model` + `procedure.train` | featurizer where compatible, splitter, CV params |

### Lock down the split and CV parameters

The cross-validation results are only statistically comparable if every recipe uses the **same splitter type, the same `random_state`, and the same `n_splits`/`n_repeats`**. Mixing a 5×5 CV on one model with a 3×3 on another produces incomparable variance estimates and will make the Tukey HSD meaningless.

```yaml
# This block must be IDENTICAL across every recipe in a comparison
procedure:
  split:
    type: ScaffoldSplitter   # same type
    params:
      random_state: 42       # same seed
      train_size: 0.8
      val_size: 0.0
      test_size: 0.2

report:
  eval:
    - type: RegressionMetrics
      params: {}
    - type: SKLearnRepeatedKFoldCrossValidation
      params:
        n_splits: 5          # same
        n_repeats: 5         # same
        random_state: 42     # same
        pXC50: true
        axes_labels: [True pAC50, Predicted pAC50]
        title: "True vs Predicted pAC50"
```

### Use ScaffoldSplitter for rigorous comparisons

`ShuffleSplitter` can flatter models that memorise cluster membership — if easy clusters land in the test set, all models look better and the ranking is less stable. `ScaffoldSplitter` (Bemis-Murcko scaffold-based) forces generalisation to unseen scaffolds and produces more conservative, reproducible rankings.

Use `ShuffleSplitter` only for quick sanity checks. For any comparison you intend to report or act on, use `ScaffoldSplitter` or `MaxDissimilaritySplitter`.

### Use enough CV repeats

5 splits × 5 repeats (25 total evaluations) is the standard. Fewer repeats give the post-hoc tests less power to detect real differences:

| n_splits × n_repeats | Power | Notes |
|---------------------|-------|-------|
| 5 × 1 | Low | Acceptable for quick screening only |
| 5 × 3 | Moderate | Minimum for actionable results |
| 5 × 5 | Good | Standard; recommended for comparisons |
| 10 × 5 | High | Use when datasets are small and variance is high |

### Concrete recipe layout

One recipe per variant; only `procedure.feat` and `procedure.model` differ:

```
comparison/
├── shared_split_eval.yaml   # document the locked-down blocks for reference
├── lgbm_recipe.yaml         # FeatureConcatenator + LGBMRegressorModel
├── rf_recipe.yaml           # FeatureConcatenator + RFRegressorModel
├── xgb_recipe.yaml          # FeatureConcatenator + XGBRegressorModel
└── chemprop_recipe.yaml     # ChemPropFeaturizer + ChemPropModel (requires DL trainer)
```

In each recipe, `data:`, `procedure.split:`, and `report.eval:` are **copy-pasted identically**. Only `procedure.feat:`, `procedure.model:`, and `procedure.train:` change.

> **DL vs sklearn in the same comparison**: ChemProp requires `val_size > 0` for early stopping and uses `PytorchLightningRepeatedKFoldCrossValidation` rather than `SKLearnRepeatedKFoldCrossValidation`. These two CV evaluators both write `cross_validation_metrics.json` in a compatible format, so `openadmet compare` can read both. Use Mode B (`--model-stats-fns`) if mixing evaluator types.

## Step 1 — Train each variant

Run `openadmet anvil` for each recipe **sequentially — do not launch runs in parallel**. Training is already internally parallelised (CPU cores for sklearn, GPU threads for DL); launching multiple runs simultaneously will cause resource contention and slow everything down rather than speeding it up.

```bash
openadmet anvil --recipe-path lgbm_recipe.yaml   --output-dir comparison/lgbm   --tag openadmet-cyp3a4-lgbm
openadmet anvil --recipe-path rf_recipe.yaml     --output-dir comparison/rf     --tag openadmet-cyp3a4-rf
openadmet anvil --recipe-path chemprop_recipe.yaml --output-dir comparison/chemprop --tag openadmet-cyp3a4-chemprop
```

Each run creates a timestamped subdirectory, e.g. `comparison/lgbm_2025-06-13_a1b2c3/`.

**Requirements for comparison:**
- All recipes must include a cross-validation evaluator (`SKLearnRepeatedKFoldCrossValidation` or `PytorchLightningRepeatedKFoldCrossValidation`) — this is what `openadmet compare` reads
- All models should be trained on the same dataset with the same target column(s)

## Step 2 — Compare with `openadmet compare`

Two modes depending on what you have available.

### Mode A — full output directories (recommended)

Pass the output directories directly. `--label-types` controls how each model is labelled in plots from the recipe metadata:

| `--label-types` value | Labels from |
|----------------------|-------------|
| `model` | Model class name (e.g. `LGBMRegressorModel`) |
| `feat` | Featurizer type |
| `biotarget` | `metadata.biotargets` |
| `tasks` | Target column names |

```bash
openadmet compare \
  --model-dirs comparison/lgbm_2025-06-13_a1b2c3 \
  --model-dirs comparison/rf_2025-06-13_b2c3d4 \
  --model-dirs comparison/chemprop_2025-06-13_c3d4e5 \
  --label-types model \
  --output-dir comparison/results \
  --report true
```

### Mode B — JSON files only

If you only have the `cross_validation_metrics.json` files (e.g. from remote runs):

```bash
openadmet compare \
  --model-stats-fns comparison/lgbm_2025-06-13_a1b2c3/cross_validation_metrics.json \
  --model-stats-fns comparison/rf_2025-06-13_b2c3d4/cross_validation_metrics.json \
  --labels "LGBM" "Random Forest" \
  --task-names my_target_column \
  --output-dir comparison/results \
  --report true
```

For **multitask models**, add `--mt-id` with a unique substring of the target column name to select which task to compare:

```bash
openadmet compare \
  --model-dirs model_a/ --model-dirs model_b/ \
  --label-types model \
  --mt-id cyp3a4 \
  --output-dir comparison/results
```

### Python API

```python
from openadmet.models.comparison.posthoc import PostHocComparison

comp = PostHocComparison()

# Mode A — full directories
comp.compare(
    model_dirs=[
        "comparison/lgbm_2025-06-13_a1b2c3",
        "comparison/rf_2025-06-13_b2c3d4",
        "comparison/chemprop_2025-06-13_c3d4e5",
    ],
    label_types=["model"],
    output_dir="comparison/results",
    report=True,
)

# Mode B — JSON files
comp.compare(
    model_stats_fns=[
        "comparison/lgbm_2025-06-13_a1b2c3/cross_validation_metrics.json",
        "comparison/rf_2025-06-13_b2c3d4/cross_validation_metrics.json",
    ],
    labels=["LGBM", "Random Forest"],
    task_names=["my_target_column"],
    output_dir="comparison/results",
    report=True,
)
```

## What `openadmet compare` produces

Metrics compared: `mse`, `mae`, `r2`, `ktau` (Kendall τ), `spearmanr`

Statistical tests performed:
- **Levene's test** — checks whether model variants have equal variance across CV folds
- **Tukey HSD** — pairwise post-hoc test for differences in means across all model pairs

Significance levels: 0.05, 0.01, 0.001

Outputs written to `--output-dir`:
- Plots: box plots of metrics across CV folds per model
- Optional PDF report (`--report true`): full summary table with statistical test results

## Metric output files

Each Anvil training run writes these JSON files to the output directory:

| File | Written by | Contents |
|------|-----------|----------|
| `regression_metrics.json` | `RegressionMetrics` | RMSE, MAE, R², Pearson r on test set |
| `classification_metrics.json` | `ClassificationMetrics` | AUROC, AUPRC, accuracy, F1 on test set |
| `cross_validation_metrics.json` | `SKLearnRepeatedKFoldCrossValidation` / `PytorchLightningRepeatedKFoldCrossValidation` | Per-fold metrics — **required for `openadmet compare`** |
| `uncertainty_calibration_metrics.json` | `UncertaintyMetrics` | Calibration metrics (ensemble only) |

## Suggested comparison recipe structure

To run a clean architecture comparison, write one base recipe and vary only the relevant block:

```
comparison/
├── base_data.yaml         # shared data block (reference with {{ANVIL_DIR}})
├── lgbm_recipe.yaml       # FeatureConcatenator + LGBM + SKLearnBasicTrainer
├── rf_recipe.yaml         # FeatureConcatenator + RF
├── xgb_recipe.yaml        # FeatureConcatenator + XGB
├── chemprop_recipe.yaml   # ChemPropFeaturizer + ChemPropModel + LightningTrainer
└── results/               # --output-dir for openadmet compare
```

Keep `metadata.tag` different for each recipe so inference columns don't collide if you later run multiple models together.
