---
license: apache-2.0
base_model: prism-ml/bonsai-image-ternary-4B-mlx-2bit
pipeline_tag: text-to-image
tags:
  - gguf
  - flux2
  - ternary
  - stable-diffusion.cpp
  - on-device
---

# Bonsai Image Ternary 4B — Q2_0 GGUF

A direct conversion of [Prism ML's Bonsai Image ternary 4B MLX checkpoint](https://huggingface.co/prism-ml/bonsai-image-ternary-4B-mlx-2bit) for native GGML inference. This is the diffusion transformer, not a complete text-to-image pipeline.

## Model

| Property | Value |
| --- | --- |
| Architecture | FLUX.2 Klein 4B |
| Format | GGUF, Q2_0 and BF16 |
| Size | 1,425,237,600 bytes (1.33 GiB) |
| Source ternary modules | 100 |
| Output Q2_0 tensors | 80 |
| Output BF16 tensors | 69 |

All 100 ternary modules are repacked without changing their decoded weight values. QKV fusion accounts for the reduced tensor count. The 69 originally unquantized BF16 tensors retain their original bits, including a required row permutation for the final adaptive layer normalization.

Each MLX group of 128 weights is split into two standard Q2_0 blocks of 64 weights with identical FP16 scales. No additional quantization or intermediate community checkpoint is used.

## Usage

Tested with [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) built using upstream GGML. See `sources.lock` for the exact tested revisions.

Supply a compatible Qwen3-4B text encoder GGUF and a FLUX.2 decoder (TAEF2 was used for the benchmark). They are not included in this repository.

```sh
sd-cli \
    --diffusion-model bonsai-image-ternary-4B-Q2_0-v2.gguf \
    --llm Qwen3-4B-Q4_K_S.gguf \
    --tae taef2.safetensors \
    --backend cpu \
    --mmap \
    --flash-attn off,diffusion=on \
    --vae-tiling \
    --cfg-scale 1.0 \
    --sampling-method euler \
    --steps 4 -t 4 -W 512 -H 512 -s 42 \
    -p "A small sailing boat in a Portuguese harbor at sunset, colorful buildings, reflections on the water, detailed photograph" \
    -o harbor.png
```

## Tested performance

CPU-only inference on a OnePlus 7 Pro (Snapdragon 855, Android/Termux), using four threads, four Euler steps, Qwen3-4B Q4_K_S conditioning and TAEF2 decoding.

| Resolution | Conditioning | Denoising | Decoding | Wall time |
| --- | ---: | ---: | ---: | ---: |
| 256 × 256 | 60.04 s | 566.96 s | 3.86 s | 631.79 s |
| 512 × 512 | 60.10 s | 1146.14 s | 32.87 s | 1240 s |

The 512 × 512 run used 1790.80 MiB peak process RSS (VmHWM) and no process swap. This is not a measurement of total system memory or a minimum hardware requirement. Both ARM64 and x86-64 CPU inference were tested.

These are single-run measurements with different prompts at the two resolutions, not a controlled performance comparison. Numerical inference parity with MLX and GPU performance have not been established.

## Reproducibility

[Conversion source and build instructions](https://github.com/datGryphon/bonsai-image-ternary-gguf).

The independent validator checks all 369 source tensors and all 149 output tensors. Every ternary module reconstructs with zero absolute error against the decoded source weights. See `validation-serialized.json` for the full report.

SHA256:

```
d86afef2cdcd1e8da060072faad49f8daf5ed41274fa715805450af4d8e9e46a
```

## Attribution

Created using Bonsai Image by Prism ML. All model training credit belongs to the upstream authors. See the [original model card](https://huggingface.co/prism-ml/bonsai-image-ternary-4B-mlx-2bit) for model details and limitations.

The BFL tensor mapping was adapted from [Aatricks/llmedge](https://github.com/Aatricks/llmedge/blob/83629b421da5a17517790a852ac53f594e3ea24a/scripts/convert_bonsai_flux2_to_bfl.py). This independent conversion changes the weight representation and tensor layout, not the trained weights. The original model's LICENSE and NOTICE.md accompany this distribution.
