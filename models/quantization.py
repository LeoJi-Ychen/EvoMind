from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any, Callable

import torch

from models.deployment import file_sha256
from multimodal.safetensors_io import SafeTensorFile


def convert_safetensors_fp16(
    source: str | Path, destination: str | Path,
    expected_sha256: str | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    source = Path(source).resolve()
    destination = Path(destination).resolve()
    if source == destination:
        raise ValueError("不能覆盖原始模型权重")
    if destination.exists():
        raise FileExistsError(f"目标权重已存在，未覆盖：{destination}")
    source_hash = file_sha256(source)
    if expected_sha256 and source_hash != expected_sha256:
        raise ValueError("原始权重 SHA-256 与发布记录不一致，停止转换")
    with source.open("rb") as handle:
        if len(handle.read(8)) != 8:
            raise ValueError("源权重头不完整")
        handle.seek(0)
        header_length = struct.unpack("<Q", handle.read(8))[0]
        source_header = json.loads(handle.read(header_length))
    metadata = source_header.get("__metadata__", {})
    if not isinstance(metadata, dict):
        metadata = {}
    metadata = {**metadata, "evomind_dtype_conversion": "fp8_to_bf16_to_fp16", "source_sha256": source_hash}
    converted_header: dict[str, Any] = {"__metadata__": metadata}
    layouts = []
    with SafeTensorFile(source) as handle:
        for key, (source_dtype, shape, start, end) in handle.tensors.items():
            size = (end - start) * 2 if source_dtype in {"F8_E4M3", "F8_E5M2"} else end - start
            dtype = "F16" if source_dtype in {"F8_E4M3", "F8_E5M2"} else source_dtype
            layouts.append((key, source_dtype, dtype, shape, size))
        offset = 0
        for key, source_dtype, dtype, shape, size in layouts:
            converted_header[key] = {
                "dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + size],
            }
            offset += size
        header_bytes = json.dumps(converted_header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        header_bytes += b" " * ((-len(header_bytes)) % 8)
        partial = destination.with_name(destination.name + ".part")
        partial.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        with partial.open("wb") as output:
            output.write(struct.pack("<Q", len(header_bytes)))
            output.write(header_bytes)
            for key, source_dtype, dtype, shape, size in layouts:
                tensor = handle.get_tensor(key, copy=False)
                if source_dtype in {"F8_E4M3", "F8_E5M2"}:
                    tensor = tensor.to(torch.bfloat16).to(torch.float16)
                if source_dtype == "BF16":
                    payload = tensor.view(torch.int16).contiguous().numpy().tobytes()
                else:
                    payload = tensor.contiguous().numpy().tobytes()
                if len(payload) != size:
                    raise ValueError(f"转换后的张量长度不一致：{key}")
                output.write(payload)
                count += 1
                del tensor, payload
                if progress and (count % 64 == 0 or count == len(layouts)):
                    progress(f"FP16 权重转换 {count}/{len(layouts)}")
        if partial.stat().st_size != 8 + len(header_bytes) + offset:
            raise ValueError("转换后的权重文件长度不一致")
        with SafeTensorFile(partial) as converted:
            if set(converted.keys()) != set(handle.keys()):
                raise ValueError("转换后的张量集合不一致")
        partial.replace(destination)
    report = {
        "source_checkpoint": str(source), "destination_checkpoint": str(destination),
        "source_sha256": source_hash, "destination_sha256": file_sha256(destination),
        "destination_dtype": "F16", "conversion": "fp8_to_bf16_to_fp16",
        "tensor_count": count, "size_bytes": destination.stat().st_size,
        "new_model_trained": False,
    }
    destination.with_suffix(".conversion.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    return report
