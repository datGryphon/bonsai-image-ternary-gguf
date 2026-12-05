#!/usr/bin/env python3
"""Repack the PrismML MLX checkpoint into native Q2_0 GGUF.

Tensor mapping adapted from Aatricks/llmedge, Apache-2.0.
Modified to pack MLX ternary weights directly and correct final AdaLN ordering.
See LICENSE and README.md for attribution.
"""

import json
import struct
from collections import Counter
from pathlib import Path

import gguf
import numpy as np

SOURCE = Path("source/transformer-packed-mflux")
OUTPUT = Path("output/bonsai-image-ternary-4B-Q2_0-v2.gguf")
Q2 = gguf.GGMLQuantizationType.Q2_0
BF16 = gguf.GGMLQuantizationType.BF16


def read_tensor(data: np.ndarray, header: dict, name: str) -> np.ndarray:
    entry = header[name]
    start, end = entry["data_offsets"]
    dtype = {"U32": "<u4", "BF16": "<u2"}[entry["dtype"]]
    return data[start:end].view(dtype).reshape(entry["shape"])


def bf16_to_float(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def pack_ternary(
    words: np.ndarray, scales: np.ndarray, biases: np.ndarray
) -> np.ndarray:
    """Split each MLX group of 128 weights into two Q2_0 blocks."""
    rows, groups = scales.shape
    assert words.shape == (rows, groups * 8)
    assert np.all(np.isfinite(scales))
    assert np.all(scales >= 0)
    np.testing.assert_array_equal(biases, -scales)

    # Q2_0 stores scales as FP16. No rounding is permitted.
    fp16_scales = scales.astype("<f2")
    np.testing.assert_array_equal(fp16_scales.astype(np.float32), scales)

    # Both formats store consecutive little-endian two-bit codes.
    payload = words.view(np.uint8).reshape(rows, groups, 2, 16)
    assert not np.any(payload & (payload >> 1) & 0x55), "Invalid ternary code 3"

    # Each block contains a two-byte scale followed by 16 packed bytes.
    blocks = np.empty((rows, groups, 2, 18), dtype=np.uint8)
    blocks[..., :2] = fp16_scales.view(np.uint8).reshape(rows, groups, 1, 2)
    blocks[..., 2:] = payload
    return blocks.reshape(rows, groups * 36)


def tensor_mapping() -> dict[str, tuple[str, ...]]:
    """Return destination names and source tensors in serialization order."""
    mapping = {
        "img_in.weight": ("x_embedder.weight",),
        "txt_in.weight": ("context_embedder.weight",),
        "time_in.in_layer.weight": ("time_guidance_embed.timestep_embedder.linear_1.weight",),
        "time_in.out_layer.weight": ("time_guidance_embed.timestep_embedder.linear_2.weight",),
        "final_layer.adaLN_modulation.1.weight": ("norm_out.linear.weight",),
        "final_layer.linear.weight": ("proj_out.weight",),
        "single_stream_modulation.lin.weight": ("single_stream_modulation.linear.weight",),
        "double_stream_modulation_img.lin.weight": ("double_stream_modulation_img.linear.weight",),
        "double_stream_modulation_txt.lin.weight": ("double_stream_modulation_txt.linear.weight",),
    }

    for i in range(5):
        src = f"transformer_blocks.{i}."
        dst = f"double_blocks.{i}."
        mapping.update({
            dst + "img_attn.qkv.weight": (
                src + "attn.to_q.weight",
                src + "attn.to_k.weight",
                src + "attn.to_v.weight",
            ),
            dst + "txt_attn.qkv.weight": (
                src + "attn.add_q_proj.weight",
                src + "attn.add_k_proj.weight",
                src + "attn.add_v_proj.weight",
            ),
            dst + "img_attn.proj.weight": (src + "attn.to_out.0.weight",),
            dst + "img_attn.norm.query_norm.scale": (src + "attn.norm_q.weight",),
            dst + "img_attn.norm.key_norm.scale": (src + "attn.norm_k.weight",),
            dst + "img_mlp.0.weight": (src + "ff.linear_in.weight",),
            dst + "img_mlp.2.weight": (src + "ff.linear_out.weight",),
            dst + "txt_attn.proj.weight": (src + "attn.to_add_out.weight",),
            dst + "txt_attn.norm.query_norm.scale": (src + "attn.norm_added_q.weight",),
            dst + "txt_attn.norm.key_norm.scale": (src + "attn.norm_added_k.weight",),
            dst + "txt_mlp.0.weight": (src + "ff_context.linear_in.weight",),
            dst + "txt_mlp.2.weight": (src + "ff_context.linear_out.weight",),
        })

    for i in range(20):
        src = f"single_transformer_blocks.{i}.attn."
        dst = f"single_blocks.{i}."
        mapping.update({
            dst + "linear1.weight": (src + "to_qkv_mlp_proj.weight",),
            dst + "linear2.weight": (src + "to_out.weight",),
            dst + "norm.query_norm.scale": (src + "norm_q.weight",),
            dst + "norm.key_norm.scale": (src + "norm_k.weight",),
        })

    return mapping


def main() -> None:
    config = json.loads((SOURCE / "quantization_config.json").read_text())
    modules = set(config["quantized_modules"])
    assert config["bits"] == 2
    assert config["group_size"] == 128
    assert len(modules) == 100

    checkpoint = SOURCE / "diffusion_pytorch_model.safetensors"
    with checkpoint.open("rb") as file:
        header_size = struct.unpack("<Q", file.read(8))[0]
        header = json.loads(file.read(header_size))
    header.pop("__metadata__", None)
    assert len(header) == 369
    data = np.memmap(checkpoint, dtype=np.uint8, mode="r", offset=8 + header_size)

    OUTPUT.parent.mkdir(exist_ok=True)
    writer = gguf.GGUFWriter(OUTPUT, "flux")
    writer.add_string("general.name", "Bonsai Image Ternary 4B")
    writer.add_string("general.license", "apache-2.0")

    consumed = set()
    counts = Counter()

    for target, sources in tensor_mapping().items():
        arrays = []
        quantized = [name.removesuffix(".weight") in modules for name in sources]
        assert all(quantized) or not any(quantized), target

        if all(quantized):
            dtype = Q2
            for name in sources:
                module = name.removesuffix(".weight")
                scale_name = module + ".scales"
                bias_name = module + ".biases"
                assert header[name]["dtype"] == "U32", name
                assert header[scale_name]["dtype"] == "BF16", scale_name
                assert header[bias_name]["dtype"] == "BF16", bias_name

                words = read_tensor(data, header, name)
                scales = bf16_to_float(read_tensor(data, header, scale_name))
                biases = bf16_to_float(read_tensor(data, header, bias_name))
                arrays.append(pack_ternary(words, scales, biases))
                consumed.update((name, scale_name, bias_name))
        else:
            dtype = BF16
            for name in sources:
                assert header[name]["dtype"] == "BF16", name
                arrays.append(read_tensor(data, header, name).view(np.uint8))
                consumed.add(name)

        tensor = arrays[0] if len(arrays) == 1 else np.concatenate(arrays, axis=0)

        # MFLUX stores scale then shift; BFL/sd.cpp expects shift then scale.
        if target == "final_layer.adaLN_modulation.1.weight":
            assert dtype == BF16 and tensor.shape[0] == 6144
            tensor = np.concatenate((tensor[3072:], tensor[:3072]), axis=0)

        writer.add_tensor(target, tensor, raw_dtype=dtype)
        counts[dtype.name] += 1
        print(f"{dtype.name:5} {target}", flush=True)

    assert consumed == set(header), sorted(set(header) - consumed)
    assert counts == {"Q2_0": 80, "BF16": 69}, counts

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    print(f"Completed: {OUTPUT}")
    print(f"Tensor counts: {dict(counts)}")
    print(f"Output bytes: {OUTPUT.stat().st_size}")


if __name__ == "__main__":
    main()
