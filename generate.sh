#!/usr/bin/env bash
set -e -o pipefail

if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
    echo 'Usage: ./generate.sh <size> "<prompt>" [backend]' >&2
    exit 1
fi

size="$1"
prompt="$2"
backend="${3:-cpu}"

mkdir -p results
output="results/$(date +%Y%m%d-%H%M%S)-$size"

time sd-cli \
    --diffusion-model models/bonsai-image-ternary-4B-Q2_0-v2.gguf \
    --llm models/Qwen3-4B-Q4_K_S.gguf \
    --tae models/taef2.safetensors \
    --backend "$backend" \
    --mmap \
    --flash-attn off,diffusion=on \
    --vae-tiling \
    --cfg-scale 1.0 \
    --sampling-method euler \
    --steps "${BONSAI_STEPS:-4}" \
    -t "${BONSAI_THREADS:-4}" \
    -s "${BONSAI_SEED:-42}" \
    -W "$size" -H "$size" \
    -p "$prompt" \
    -o "$output.png" \
    -v 2>&1 | tee "$output.log"
