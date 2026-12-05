#!/usr/bin/env bash
set -e

if [ "$#" -ne 2 ]; then
    echo 'Usage: ./generate.sh <size> "<prompt>"' >&2
    exit 1
fi

size="$1"
prompt="$2"

mkdir -p results
output="results/$(date +%Y%m%d-%H%M%S).png"

sd-cli \
    --diffusion-model models/bonsai-image-ternary-4B-Q2_0-v2.gguf \
    --llm models/Qwen3-4B-Q4_K_S.gguf \
    --tae models/taef2.safetensors \
    --backend cpu \
    --mmap \
    --flash-attn off,diffusion=on \
    --vae-tiling \
    --cfg-scale 1.0 \
    --sampling-method euler \
    --steps 4 \
    -t 4 \
    -W "$size" -H "$size" \
    -p "$prompt" \
    -o "$output" \
    -v
