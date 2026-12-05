# Bonsai Image Ternary GGUF

Direct, lossless conversion of [Prism ML's official Bonsai Image ternary 4B MLX checkpoint](https://huggingface.co/prism-ml/bonsai-image-ternary-4B-mlx-2bit) to native GGML Q2_0 for [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp).

No intermediate checkpoint, requantization or custom kernels are required.

## Conversion

- Split each 128-weight MLX group into two 64-weight Q2_0 blocks, retaining the trained scale exactly.
- Map the transformer tensors to the BFL layout and fuse the double-stream Q, K and V projections.
- Preserve all 69 originally unquantized BF16 tensors, with the required scale/shift row permutation in the final adaptive layer normalization.

All 100 ternary source modules are represented by 80 Q2_0 tensors after QKV fusion. The independent validator checks every serialized tensor against the original checkpoint, including the BF16 values and final normalization permutation.

The resulting transformer is 1,425,237,600 bytes (1.33 GiB). The source revisions are recorded in [sources.lock](sources.lock).

## Build

Requires Python 3.12, uv, Git and curl.

```sh
bash build.sh
```

The build downloads the two source files if absent, converts them and validates the resulting GGUF. The committed `uv.lock` defines the Python environment.

Expected SHA256:

```
d86afef2cdcd1e8da060072faad49f8daf5ed41274fa715805450af4d8e9e46a
```

### NixOS

```sh
nix-shell -p python312 uv git curl
export UV_PYTHON_DOWNLOADS=never
export UV_PYTHON_PREFERENCE=only-system
export LD_LIBRARY_PATH="$(nix-build '<nixpkgs>' -A stdenv.cc.cc.lib --no-out-link)/lib:$LD_LIBRARY_PATH"
bash build.sh
```

An existing source directory can be symlinked into the repository to avoid downloading the checkpoint again.

## Usage and benchmarks

See [MODEL_CARD.md](MODEL_CARD.md) for the tested inference command and CPU benchmark results. The GGUF contains the diffusion transformer only; a compatible text encoder and decoder are required.

### Local inference on NixOS

From the repository root:

```sh
nix-shell
./stage-models.sh
sd-cli --list-devices
./generate.sh 512 "A small sailing boat in a Portuguese harbor at sunset" vulkan0
```

The shell builds the pinned sd.cpp revision against upstream GGML with CPU and Vulkan support, using native CPU optimizations. Vulkan uses the host's installed graphics driver. The local Ninja build is reused on subsequent shell entries. The staging script downloads only missing files, using the published transformer and the encoder and decoder used in the original tests.

The optional third argument is passed directly to sd.cpp as its backend assignment. Use device names reported by `sd-cli --list-devices`.

```sh
./generate.sh 256 "A red fox in a snowy forest" cpu
./generate.sh 256 "A red fox in a snowy forest" vulkan0
./generate.sh 256 "A red fox in a snowy forest" te=cpu,diffusion=vulkan0,vae=cpu
```

Images and logs are saved in `results/` with timestamped filenames. The defaults are four CPU threads, four Euler steps and seed 42. Override them with `BONSAI_THREADS`, `BONSAI_STEPS` or `BONSAI_SEED` when needed.

Vulkan support has not yet been benchmarked. CUDA and Android/Termux builds are outside the scope of this shell.

To reproduce the transformer locally instead of downloading it, run `bash build.sh` inside the shell, then:

```sh
mkdir -p models
ln -s ../output/bonsai-image-ternary-4B-Q2_0-v2.gguf models/
./stage-models.sh
```

## Publication

Create a model repository on Hugging Face and configure these GitHub Actions settings:

- Repository variable `HF_MODEL_REPO`: the destination model repository, in `owner/name` format.
- Repository secret `HF_TOKEN_WRITE`: a Hugging Face token with write access to that repository.

Run **Publish GGUF** manually from `main`. It rebuilds and validates the model before uploading the GGUF, validation report, source revisions, model card, and original model license and notice together. Ordinary CI does not publish or use the write token.

## Credits and license

Created using Bonsai Image by Prism ML. The model is derived from Black Forest Labs' FLUX.2 [klein] 4B. Model weights retain their upstream Apache-2.0 license and notice.

The tensor-name mapping is adapted from [Aatricks/llmedge's BFL converter](https://github.com/Aatricks/llmedge/blob/83629b421da5a17517790a852ac53f594e3ea24a/scripts/convert_bonsai_flux2_to_bfl.py), licensed under Apache-2.0. This implementation adds direct MLX-to-Q2_0 packing and corrects the final AdaLN scale/shift ordering.

See [LICENSE](LICENSE) for the conversion code's Apache-2.0 license, including the original Aatricks copyright notice. This is an independent conversion, not an official Prism ML release.
