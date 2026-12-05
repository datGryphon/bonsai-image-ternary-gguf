#!/usr/bin/env bash
set -e

source sources.lock

url="https://huggingface.co/$model_repo/resolve/$model_revision/transformer-packed-mflux"
src="source/transformer-packed-mflux"

mkdir -p "$src" output

if [ ! -f "$src/diffusion_pytorch_model.safetensors" ]; then
    curl -fL "$url/diffusion_pytorch_model.safetensors" \
        -o "$src/diffusion_pytorch_model.safetensors"
fi

if [ ! -f "$src/quantization_config.json" ]; then
    curl -fL "$url/quantization_config.json" \
        -o "$src/quantization_config.json"
fi

uv run --locked python convert.py
uv run --locked python validate.py
