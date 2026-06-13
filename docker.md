# Running Anvil in Docker

The official OpenADMET container image is pre-built with CUDA 12.4, `pytorch-gpu`, and a full `openadmet` installation. Use it when the local environment is unavailable or you need a reproducible, isolated runtime.

**Image:** `ghcr.io/openadmet/openadmet-models:main`

```bash
docker pull ghcr.io/openadmet/openadmet-models:main
```

## CPU-only run

No special host requirements — standard Docker suffices.

```bash
docker run --rm \
  -v $(pwd):/workspace \
  -w /workspace \
  ghcr.io/openadmet/openadmet-models:main \
  openadmet anvil --recipe-path recipe.yaml --output-dir anvil_output
```

## GPU-accelerated run (recommended for DL)

Requires the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) on the host.

```bash
docker run --rm \
  --gpus all \
  -v $(pwd):/workspace \
  -w /workspace \
  ghcr.io/openadmet/openadmet-models:main \
  openadmet anvil --recipe-path recipe.yaml --output-dir anvil_output
```

For inference, add `--accelerator gpu`:

```bash
docker run --rm \
  --gpus all \
  -v $(pwd):/workspace \
  -w /workspace \
  ghcr.io/openadmet/openadmet-models:main \
  openadmet predict \
    --input-path compounds.csv \
    --input-col OPENADMET_SMILES \
    --model-dir anvil_output_2025-06-13_a1b2c3 \
    --output-csv predictions.csv \
    --accelerator gpu
```

## Path handling inside the container

The `-v $(pwd):/workspace` flag mounts your current directory to `/workspace` inside the container. All paths in the recipe must be **container-internal paths** — i.e. relative to `/workspace`.

`{{ANVIL_DIR}}` resolves to the recipe file's parent directory inside the container, so it works correctly as long as the recipe lives within the mounted volume:

```yaml
data:
  resource: "{{ANVIL_DIR}}/my_data.csv"   # resolves to /workspace/my_data.csv ✓
```

Absolute host paths (e.g. `/home/user/data/my_data.csv`) will not resolve inside the container unless you mount them separately.

## Persisting outputs

The container is stateless — write outputs to the mounted volume so they survive the run:

```bash
docker run --rm \
  --gpus all \
  -v $(pwd):/workspace \
  -w /workspace \
  ghcr.io/openadmet/openadmet-models:main \
  openadmet anvil \
    --recipe-path recipe.yaml \
    --output-dir /workspace/anvil_output   # explicit /workspace prefix keeps output on host
```

## Caching the CheMeleon weights

On first use, `from_foundation: chemeleon` downloads `chemeleon_mp.pt` from Zenodo to `~/.chemprop/` inside the container — which is discarded when the container exits. Mount the host cache directory to avoid re-downloading on every run:

```bash
docker run --rm \
  --gpus all \
  -v $(pwd):/workspace \
  -v ~/.chemprop:/home/mambauser/.chemprop \
  -w /workspace \
  ghcr.io/openadmet/openadmet-models:main \
  openadmet anvil --recipe-path recipe.yaml --output-dir /workspace/anvil_output
```

## Weights & Biases logging

Pass the W&B API key as an environment variable:

```bash
docker run --rm \
  --gpus all \
  -v $(pwd):/workspace \
  -w /workspace \
  -e WANDB_API_KEY=$WANDB_API_KEY \
  ghcr.io/openadmet/openadmet-models:main \
  openadmet anvil --recipe-path recipe.yaml --output-dir /workspace/anvil_output
```

Set `use_wandb: true` and `wandb_project: my-project` in the recipe's `train.params` block.

## Quick reference

| Scenario | Key flags |
|----------|-----------|
| CPU only | *(none beyond `-v`)* |
| GPU | `--gpus all` |
| CheMeleon caching | `-v ~/.chemprop:/home/mambauser/.chemprop` |
| W&B logging | `-e WANDB_API_KEY=$WANDB_API_KEY` |
| Persist outputs | use `/workspace/` prefix in `--output-dir` |
