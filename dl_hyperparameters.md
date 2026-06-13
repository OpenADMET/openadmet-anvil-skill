# DL Hyperparameters — ChemPropModel & LightningTrainer

**Start here for all DL recipes.** Use WebFetch to fetch the current canonical recipe from optimus-prime and copy `model.params` and `train.params` verbatim. Do not guess or invent values.

## Canonical Hyperparameter Reference — Fetch from optimus-prime

| Scenario | Raw URL to fetch |
|----------|-----------------|
| Single-task, CheMeleon (default) ⭐ | `https://raw.githubusercontent.com/OpenADMET/optimus-prime/main/canonical_recipes/single_task/chemeleon/chemeleon.yaml` |
| Multitask, CheMeleon ⭐ | `https://raw.githubusercontent.com/OpenADMET/optimus-prime/main/canonical_recipes/multitask/chemeleon/chemeleon.yaml` |
| Single-task, ChemProp from scratch | `https://raw.githubusercontent.com/OpenADMET/optimus-prime/main/canonical_recipes/single_task/chemprop/chemprop.yaml` |
| Multitask, ChemProp from scratch | `https://raw.githubusercontent.com/OpenADMET/optimus-prime/main/canonical_recipes/multitask/chemprop/chemprop.yaml` |

Use WebFetch on the appropriate URL, extract `model.params` and `train.params`, and copy them into the recipe. These are the currently validated production hyperparameters — they may differ from any values mentioned elsewhere in this skill.

## ChemPropModel — Architecture Parameters

| Parameter | Default | Options / Notes |
|-----------|---------|-----------------|
| `n_tasks` | `1` | Must equal `len(target_cols)` |
| `messages` | `"bond"` | `"bond"` (D-MPNN, recommended) or `"atom"` (A-MPNN) |
| `aggregation` | `"norm"` | `"norm"` or `"mean"` |
| `depth` | `3` | Message passing steps; range 2–6 |
| `message_hidden_dim` | `300` | MPNN hidden size |
| `ffn_hidden_dim` | `300` | FFN hidden size |
| `ffn_num_layers` | `1` | Number of FFN layers |
| `dropout` | `0.0` | Applied in both MPNN and FFN |
| `batch_norm` | `False` | Batch normalisation after aggregation |
| `normalized_targets` | `True` | Standardise targets; predictions unscaled automatically |
| `from_foundation` | `null` | `"chemeleon"` loads pre-trained MPNN encoder (downloads `~/.chemprop/chemeleon_mp.pt` on first use). **Overrides `depth`, `message_hidden_dim`, `messages`, `aggregation`.** FFN always trained from scratch. |

**CheMeleon recipe — parameter keys (fill values from optimus-prime):**
```yaml
model:
  type: ChemPropModel
  params:
    n_tasks: <from your recipe>
    from_foundation: chemeleon
    ffn_hidden_dim: <from optimus-prime>
    ffn_num_layers: <from optimus-prime>
    dropout: <from optimus-prime>
    batch_norm: <from optimus-prime>
```

**From-scratch recipe — parameter keys (fill values from optimus-prime):**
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

**Lightweight / CPU-friendly (code defaults; no optimus-prime lookup needed):**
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

## ChemPropModel — Learning Rate Parameters

Global/component-override pattern: `max_lr` is the master LR; MPNN and FFN inherit it unless explicitly overridden.

| Parameter | Default | Notes |
|-----------|---------|-------|
| `max_lr` | `1e-3` | Master peak learning rate |
| `init_lr` | `max_lr × 0.1` | Starting LR (Noam warm-up) |
| `final_lr` | `max_lr × 0.01` | Minimum LR at end of training |
| `mpnn_lr` | `max_lr` | Override peak LR for MPNN only |
| `ffn_lr` | `max_lr` | Override peak LR for FFN only |
| `weight_decay` | `0.0` | Global AdamW weight decay |
| `mpnn_weight_decay` | `weight_decay` | Override for MPNN |
| `ffn_weight_decay` | `weight_decay` | Override for FFN |
| `scheduler` | `"noam"` | `"noam"` (warm-up + exponential decay) or `"plateau"` |
| `warmup_epochs` | `2` | Noam only — ramp LR from `init_lr` to `max_lr` |
| `reduce_lr_factor` | `0.1` | Plateau only — multiplicative reduction factor |
| `reduce_lr_patience` | `10` | Plateau only — epochs without improvement |

**Noam scheduler** (default): LR ramps linearly over `warmup_epochs`, then decays exponentially to `final_lr`. Works well without tuning.

**Plateau scheduler** (irregular training dynamics):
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

**Differential LR for fine-tuning** (slow MPNN, fast FFN):
```yaml
model:
  type: ChemPropModel
  params:
    from_foundation: chemeleon
    mpnn_lr: 1.0e-5
    ffn_lr: 1.0e-3
    mpnn_weight_decay: 0.0
    ffn_weight_decay: 1.0e-4
```

## LightningTrainer Parameters

| Parameter | Default | Notes |
|-----------|---------|-------|
| `accelerator` | `"gpu"` | `"gpu"`, `"cpu"`, `"mps"` (Apple), `"auto"` |
| `devices` | `1` | Number of GPUs; `-1` for all available |
| `max_epochs` | `20` | Use value from optimus-prime canonical recipe |
| `early_stopping` | `False` | Strongly recommended for production runs |
| `early_stopping_patience` | `10` | Epochs without improvement before stopping |
| `early_stopping_mode` | `"min"` | `"min"` for loss metrics, `"max"` for score metrics |
| `early_stopping_min_delta` | `0.001` | Minimum improvement to reset patience counter |
| `monitor_metric` | (from model) | `"val_loss"` default; `"train_loss"` if no val set |
| `gradient_clip_val` | `0.0` | `1.0` or `5.0` to prevent gradient explosion |
| `precision` | `32` | `16` or `"bf16"` for mixed precision (faster on A100/H100) |
| `accumulate_grad_batches` | `1` | Simulate larger batch sizes without extra memory |
| `deterministic` | `False` | `True` for reproducibility (may reduce throughput) |
| `use_wandb` | `False` | Log to W&B; set `wandb_project` too |
| `wandb_project` | `"openadmet-testing"` | W&B project name |
| `fast_dev_run` | `False` | Runs one batch — smoke test before full training |
| `limit_train_batches` | `1.0` | Float (fraction) or int (count) — useful for debugging |

**Trainer structure (fill values from optimus-prime):**
```yaml
train:
  type: LightningTrainer
  params:
    accelerator: gpu
    max_epochs: <from optimus-prime>
    early_stopping: true
    early_stopping_patience: <from optimus-prime>
    early_stopping_mode: min
    early_stopping_min_delta: <from optimus-prime>
    monitor_metric: val_loss
    use_wandb: false
```

**Mixed precision (GPU speedup ~2×):**
```yaml
train:
  type: LightningTrainer
  params:
    accelerator: gpu
    precision: 16   # or "bf16" on Ampere+ GPUs
    # remaining params from optimus-prime
```

**Debug smoke test:**
```yaml
train:
  type: LightningTrainer
  params:
    accelerator: cpu
    fast_dev_run: true
```

## Weight Freezing

When loading from `param_path`/`serial_path` (see `fine_tuning.md`):

```yaml
procedure:
  model:
    type: ChemPropModel
    params: {}
    param_path: "{{ANVIL_DIR}}/pretrained/model.json"
    serial_path: "{{ANVIL_DIR}}/pretrained/model.pth"
    freeze_weights:
      message_passing: true   # freeze MPNN encoder
      batch_norm: true
      ffn_layers: 0           # 0 = train all FFN; N = freeze first N layers
```

| Goal | `message_passing` | `batch_norm` | `ffn_layers` |
|------|-------------------|--------------|--------------|
| Domain adaptation — small new dataset | `true` | `true` | `0` |
| Task adaptation — related target, medium data | `true` | `false` | `0` |
| Full fine-tuning — large dataset | `false` | `false` | `0` |
| Partial FFN freeze — prevent catastrophic forgetting | `true` | `true` | `2` |
