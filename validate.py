#!/usr/bin/env python3
"""Validate the serialized GGUF against the original MLX checkpoint."""

import hashlib
import json
import struct
from collections import Counter, defaultdict
from pathlib import Path

import gguf
import numpy as np

SOURCE = Path("source/transformer-packed-mflux")
MODEL = Path("output/bonsai-image-ternary-4B-Q2_0-v2.gguf")
REPORT = Path("output/validation-serialized.json")

SOURCE_HASHES = {
    "diffusion_pytorch_model.safetensors": "b21737bdf02690b7d662907781c4dc8b8bf22a2c98b823b1ca3336f48371a84f",
    "quantization_config.json": "6a792a07051e534b177aefaac5222796ec13bbdd1a597a2b08695b4c6c75fec7",
}
REFERENCE_SHA = "d86afef2cdcd1e8da060072faad49f8daf5ed41274fa715805450af4d8e9e46a"

TOP_LEVEL = {
    "x_embedder.weight": "img_in.weight",
    "context_embedder.weight": "txt_in.weight",
    "time_guidance_embed.timestep_embedder.linear_1.weight": "time_in.in_layer.weight",
    "time_guidance_embed.timestep_embedder.linear_2.weight": "time_in.out_layer.weight",
    "norm_out.linear.weight": "final_layer.adaLN_modulation.1.weight",
    "proj_out.weight": "final_layer.linear.weight",
    "single_stream_modulation.linear.weight": "single_stream_modulation.lin.weight",
    "double_stream_modulation_img.linear.weight": "double_stream_modulation_img.lin.weight",
    "double_stream_modulation_txt.linear.weight": "double_stream_modulation_txt.lin.weight",
}
DOUBLE_BLOCK = {
    "attn.to_q.weight": ("img_attn.qkv.weight", 0),
    "attn.to_k.weight": ("img_attn.qkv.weight", 1),
    "attn.to_v.weight": ("img_attn.qkv.weight", 2),
    "attn.add_q_proj.weight": ("txt_attn.qkv.weight", 0),
    "attn.add_k_proj.weight": ("txt_attn.qkv.weight", 1),
    "attn.add_v_proj.weight": ("txt_attn.qkv.weight", 2),
    "attn.to_out.0.weight": ("img_attn.proj.weight", 0),
    "attn.to_add_out.weight": ("txt_attn.proj.weight", 0),
    "attn.norm_q.weight": ("img_attn.norm.query_norm.scale", 0),
    "attn.norm_k.weight": ("img_attn.norm.key_norm.scale", 0),
    "attn.norm_added_q.weight": ("txt_attn.norm.query_norm.scale", 0),
    "attn.norm_added_k.weight": ("txt_attn.norm.key_norm.scale", 0),
    "ff.linear_in.weight": ("img_mlp.0.weight", 0),
    "ff.linear_out.weight": ("img_mlp.2.weight", 0),
    "ff_context.linear_in.weight": ("txt_mlp.0.weight", 0),
    "ff_context.linear_out.weight": ("txt_mlp.2.weight", 0),
}
SINGLE_BLOCK = {
    "attn.to_qkv_mlp_proj.weight": "linear1.weight",
    "attn.to_out.weight": "linear2.weight",
    "attn.norm_q.weight": "norm.query_norm.scale",
    "attn.norm_k.weight": "norm.key_norm.scale",
}


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def map_source(name: str) -> tuple[str, int]:
    """Resolve source names independently of the converter."""
    if name in TOP_LEVEL:
        return TOP_LEVEL[name], 0

    block, index, suffix = name.split(".", 2)
    if block == "transformer_blocks":
        assert 0 <= int(index) < 5, name
        target, order = DOUBLE_BLOCK[suffix]
        return f"double_blocks.{index}.{target}", order

    assert block == "single_transformer_blocks", name
    assert 0 <= int(index) < 20, name
    return f"single_blocks.{index}.{SINGLE_BLOCK[suffix]}", 0


def read_tensor(data: np.ndarray, header: dict, name: str, dtype: str) -> np.ndarray:
    entry = header[name]
    assert entry["dtype"] == dtype, name
    start, end = entry["data_offsets"]
    storage = {"U32": "<u4", "BF16": "<u2"}[dtype]
    return data[start:end].view(storage).reshape(entry["shape"])


def bf16_to_float(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def validate_ternary(
    words: np.ndarray,
    scale_bits: np.ndarray,
    bias_bits: np.ndarray,
    packed: np.ndarray,
    name: str,
) -> None:
    """Compare MLX affine decoding with upstream GGUF dequantization."""
    rows, groups = scale_bits.shape
    assert words.shape == (rows, groups * 8), name
    assert bias_bits.shape == scale_bits.shape, name
    assert packed.shape == (rows, groups * 36), name
    shifts = np.arange(0, 32, 2, dtype=np.uint32)

    # Decode 64 rows at a time to bound memory consumption.
    for start in range(0, rows, 64):
        batch = slice(start, start + 64)
        scales = bf16_to_float(scale_bits[batch])
        biases = bf16_to_float(bias_bits[batch])
        np.testing.assert_array_equal(biases, -scales, err_msg=name)

        codes = ((words[batch, :, None] >> shifts) & 3).reshape(-1, groups, 128)
        assert not np.any(codes == 3), name
        expected = codes.astype(np.float32) * scales[..., None] + biases[..., None]
        expected = expected.reshape(-1, groups * 128)

        actual = gguf.dequantize(packed[batch], gguf.GGMLQuantizationType.Q2_0)
        np.testing.assert_array_equal(actual, expected, err_msg=name)


def validate_bf16(actual: np.ndarray, expected: np.ndarray, name: str) -> None:
    assert actual.shape == expected.shape, name
    if name == "norm_out.linear.weight":
        assert expected.shape == (6144, 3072)
        np.testing.assert_array_equal(actual[:3072], expected[3072:], err_msg=name)
        np.testing.assert_array_equal(actual[3072:], expected[:3072], err_msg=name)
    else:
        np.testing.assert_array_equal(actual, expected, err_msg=name)


def main() -> None:
    for filename, expected in SOURCE_HASHES.items():
        assert sha256(SOURCE / filename) == expected, filename

    config = json.loads((SOURCE / "quantization_config.json").read_text())
    assert (config["bits"], config["group_size"]) == (2, 128)
    modules = set(config["quantized_modules"])
    assert len(modules) == 100

    checkpoint = SOURCE / "diffusion_pytorch_model.safetensors"
    with checkpoint.open("rb") as file:
        header_size = struct.unpack("<Q", file.read(8))[0]
        header = json.loads(file.read(header_size))
    header.pop("__metadata__", None)
    assert len(header) == 369
    data = np.memmap(checkpoint, dtype=np.uint8, mode="r", offset=8 + header_size)

    mapping = defaultdict(list)
    for name in header:
        if name.endswith((".scales", ".biases")) and name.rsplit(".", 1)[0] in modules:
            continue
        target, order = map_source(name)
        mapping[target].append((order, name))

    reader = gguf.GGUFReader(MODEL)
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    assert len(reader.tensors) == len(tensors) == 149
    assert tensors.keys() == mapping.keys()

    consumed = set()
    counts = Counter()
    validated = {}

    for target, sources in mapping.items():
        tensor = tensors[target]
        sources.sort()
        assert [order for order, _ in sources] == list(range(len(sources))), target
        names = [name for _, name in sources]
        quantized = [name.removesuffix(".weight") in modules for name in names]
        assert all(quantized) or not any(quantized), target
        shape = tuple(map(int, tensor.shape[::-1]))
        counts[tensor.tensor_type.name] += 1

        if all(quantized):
            assert tensor.tensor_type == gguf.GGMLQuantizationType.Q2_0, target
            rows, cols = shape
            packed = tensor.data.view(np.uint8).reshape(rows, cols // 64 * 18)
            offset = 0

            for name in names:
                module = name.removesuffix(".weight")
                scale_name = module + ".scales"
                bias_name = module + ".biases"
                words = read_tensor(data, header, name, "U32")
                scales = read_tensor(data, header, scale_name, "BF16")
                biases = read_tensor(data, header, bias_name, "BF16")
                n, groups = scales.shape
                assert cols == groups * 128 and offset + n <= rows, name

                validate_ternary(words, scales, biases, packed[offset:offset + n], name)
                offset += n
                consumed.update((name, scale_name, bias_name))
                validated[module] = {
                    "target": target,
                    "shape": [n, cols],
                    "max_abs_error": 0.0,
                }

            assert offset == rows, target
        else:
            assert tensor.tensor_type == gguf.GGMLQuantizationType.BF16, target
            assert len(names) == 1, target
            name = names[0]
            expected = read_tensor(data, header, name, "BF16")
            actual = tensor.data.view("<u2").reshape(shape)
            validate_bf16(actual, expected, name)
            consumed.add(name)

        print(f"PASS {target}", flush=True)

    assert consumed == set(header), sorted(set(header) - consumed)
    assert validated.keys() == modules
    assert counts == {"Q2_0": 80, "BF16": 69}, counts

    digest = sha256(MODEL)
    report = {
        "source_sha256": SOURCE_HASHES,
        "source_tensors": len(consumed),
        "output_tensors": dict(counts),
        "validated_modules": validated,
        "bf16_bit_exact": True,
        "final_adaln_row_swap_verified": True,
        "max_abs_error": 0.0,
        "gguf_bytes": MODEL.stat().st_size,
        "gguf_sha256": digest,
        "matches_reference_sha256": digest == REFERENCE_SHA,
    }
    REPORT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    print(f"PASS: all {len(consumed)} source tensors, {len(tensors)} output tensors")
    print(f"SHA256: {digest}")
    assert digest == REFERENCE_SHA, "Serialized values match, but reference SHA256 differs"
    print("PASS: byte-for-byte reference artifact match")


if __name__ == "__main__":
    main()
