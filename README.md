# Bonsai Image Ternary GGUF

Reproducible conversion of [PrismML's Bonsai Image ternary 4B MLX checkpoint](https://huggingface.co/prism-ml/bonsai-image-ternary-4B-mlx-2bit) to the native GGML Q2_0 format for stable-diffusion.cpp.

The conversion preserves the trained ternary weights without requantization, retains BF16 supporting tensors, and corrects the final adaptive layer normalization scale/shift ordering for BFL-style tensor layouts.

## Build

Requires Python 3.12, uv, Git and curl. Run from the repository root.

```sh
uv lock --python 3.12
bash build.sh
```

The build downloads only the packed transformer and its configuration, converts the weights, and verifies every serialized tensor against the source. Files are stored under `source/` and `output/`.

The reference GGUF contains 80 Q2_0 and 69 BF16 tensors, with zero reconstruction error for the 100 source ternary modules. Expected SHA256:

```
d86afef2cdcd1e8da060072faad49f8daf5ed41274fa715805450af4d8e9e46a
```

## Status

Draft conversion and validation pipeline. The original experimental implementation was validated on x86 and ARM64 CPU with upstream GGML. This refactor must reproduce the reference artifact before publication.

The source checkpoint and upstream runtime have their own licenses. See the upstream repositories for their terms. Model publication and attribution documentation are pending.
