#!/usr/bin/env bash
set -e

mkdir -p models

if [ ! -f models/bonsai-image-ternary-4B-Q2_0-v2.gguf ]; then
    curl -fL --remove-on-error \
        https://huggingface.co/datGryphon/Bonsai-Image-Ternary-4B-GGUF/resolve/main/bonsai-image-ternary-4B-Q2_0-v2.gguf \
        -o models/bonsai-image-ternary-4B-Q2_0-v2.gguf
fi

if [ ! -f models/Qwen3-4B-Q4_K_S.gguf ]; then
    curl -fL --remove-on-error \
        https://huggingface.co/manishdashsharma/flux2-klein-4b-gguf/resolve/main/Qwen3-4B-Q4_K_S.gguf \
        -o models/Qwen3-4B-Q4_K_S.gguf
fi

if [ ! -f models/taef2.safetensors ]; then
    curl -fL --remove-on-error \
        https://huggingface.co/madebyollin/taef2/resolve/bd244eb/taef2.safetensors \
        -o models/taef2.safetensors
fi
