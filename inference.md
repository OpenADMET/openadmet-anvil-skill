# Inference — `openadmet predict`

After training, use `openadmet predict` to score new compounds against a trained model directory.

## Output columns

For each model and task loaded:
- `OADMET_PRED_<tag>_<taskname>` — predicted value
- `OADMET_STD_<tag>_<taskname>` — uncertainty (NaN for non-ensemble models)
- `OADMET_<AQ_FXN>_<tag>_<taskname>` — acquisition function score (if requested)

`<tag>` comes from `metadata.tag` in the recipe (or `--tag` override used at training time).

## CLI

**Use `--accelerator gpu` whenever a GPU is available** — DL model inference is significantly faster on GPU, especially for large compound libraries or ensemble models. Fall back to `cpu` only if no GPU is present. Sklearn models ignore this flag.

```bash
# Single model, CSV input — GPU recommended
openadmet predict \
  --input-path compounds.csv \
  --input-col OPENADMET_SMILES \
  --model-dir anvil_training_2025-06-13_a1b2c3 \
  --output-csv predictions.csv \
  --accelerator gpu   # use cpu if no GPU available

# Multiple models in one pass (columns appended sequentially)
openadmet predict \
  --input-path compounds.csv \
  --input-col OPENADMET_SMILES \
  --model-dir model_a/ \
  --model-dir model_b/ \
  --output-csv predictions.csv \
  --accelerator gpu
```

Accepted input formats: `.csv`, `.parquet`, `.sdf`. For SDF files, `--input-col` must match the SMILES property name in the SDF.

## Python API

```python
from openadmet.models.inference.inference import predict

# Returns a DataFrame with prediction columns appended
df = predict(
    input_path="compounds.csv",   # str, Path, pd.DataFrame, or .parquet/.sdf path
    input_col="OPENADMET_SMILES",
    model_dir="anvil_training_2025-06-13_a1b2c3",  # str, Path, or list of either
    write_csv=True,
    output_csv="predictions.csv",
    accelerator="gpu",            # "gpu" recommended; "cpu" if no GPU available
)

# Manual model loading for custom inference
from openadmet.models.inference.inference import load_anvil_model_and_metadata

model, feat, metadata, data_spec = load_anvil_model_and_metadata("anvil_training_2025-06-13_a1b2c3")
feat_data = feat.featurize(smiles_series)
X_feat = feat_data[0]
predictions = model.predict(X_feat)                         # shape (n_molecules, n_tasks)
predictions, std = model.predict(X_feat, return_std=True)   # ensemble only
```

## Active Learning Acquisition Functions

Ensemble models only — adds extra columns `OADMET_<AQ_FXN>_<tag>_<taskname>`. Silently produces NaN on non-ensemble models.

| Function | Column suffix | Use when | Required args |
|----------|--------------|----------|---------------|
| `ucb` | `OADMET_UCB_...` | Exploration/exploitation balance | `--beta` (e.g. `1.5`) |
| `ei` | `OADMET_EI_...` | Targeting improvement over best known | `--best-y`, `--xi` |
| `pi` | `OADMET_PI_...` | Probability of improvement over threshold | `--best-y`, `--xi` |

```bash
# Upper Confidence Bound
openadmet predict \
  --input-path compounds.csv \
  --input-col OPENADMET_SMILES \
  --model-dir ensemble_model/ \
  --output-csv predictions.csv \
  --aq-fxn ucb --beta 1.5

# Expected Improvement
openadmet predict \
  --model-dir ensemble_model/ \
  --input-path compounds.csv \
  --input-col OPENADMET_SMILES \
  --output-csv predictions.csv \
  --aq-fxn ei --best-y 8.2 --xi 0.01
```

```python
df = predict(
    input_path="compounds.csv",
    input_col="OPENADMET_SMILES",
    model_dir="ensemble_model/",
    aq_fxn_args={
        "ucb": {"beta": 1.5},
        # "ei": {"best_y": 8.2, "xi": 0.01},
    },
)
```

## Finding the model directory

`model_dir` must point to the **timestamped output directory** created by `openadmet anvil` — not the recipe file. It must contain a `recipe_components/` subdirectory:

```
anvil_training_2025-06-13_a1b2c3/
├── recipe_components/
│   ├── metadata.yaml
│   ├── procedure.yaml
│   ├── data.yaml
│   └── eval.yaml
├── model.json
├── model.pkl
└── ...
```

For ensemble models, serialised submodels live in `bootstrap_0/`, `bootstrap_1/`, etc. — `load_anvil_model_and_metadata` discovers them automatically via glob.
