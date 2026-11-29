from __future__ import annotations

import json
import math
import os
import threading
from pathlib import Path
from typing import Any


class SafeTensorFile:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.file = None
        self.tensors: dict[str, tuple[str, tuple[int, ...], int, int]] = {}
        self._lock = threading.Lock()

    def __enter__(self) -> SafeTensorFile:
        self.file = self.path.open("rb")
        header_length_bytes = self.file.read(8)
        if len(header_length_bytes) != 8:
            raise ValueError(f"safetensors 文件头不完整：{self.path}")
        header_length = int.from_bytes(header_length_bytes, "little")
        if header_length <= 0 or header_length > 100_000_000:
            raise ValueError(f"safetensors 文件头大小无效：{self.path}")
        header = json.loads(self.file.read(header_length))
        data_start = 8 + header_length
        file_size = self.path.stat().st_size
        for key, descriptor in header.items():
            if key == "__metadata__":
                continue
            start, end = descriptor["data_offsets"]
            shape = tuple(descriptor["shape"])
            dtype = descriptor["dtype"]
            item_size = self._torch_dtype(dtype).itemsize
            if (
                not isinstance(start, int) or not isinstance(end, int)
                or start < 0 or end < start or data_start + end > file_size
                or end - start != math.prod(shape) * item_size
            ):
                raise ValueError(f"safetensors 张量区间无效：{key}")
            self.tensors[key] = (dtype, shape, data_start + start, data_start + end)
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if self.file is not None:
            self.file.close()
            self.file = None

    def keys(self):
        return self.tensors.keys()

    def get_tensor(self, key: str, copy: bool = True):
        import torch
        if self.file is None:
            raise RuntimeError("SafeTensorFile 必须在上下文管理器中使用")
        dtype, shape, start, end = self.tensors[key]
        with self._lock:
            self.file.seek(start)
            payload = self.file.read(end - start)
        if len(payload) != end - start:
            raise OSError(f"张量读取不完整：{key}")
        if copy:
            payload = bytearray(payload)
        if os.environ.get("EVOMIND_TRACE_TENSORS") == "1":
            print(f"tensor {key} dtype={dtype} shape={shape} copy={copy}", flush=True)
        return torch.frombuffer(payload, dtype=self._torch_dtype(dtype)).reshape(shape)

    @staticmethod
    def _torch_dtype(name: str) -> Any:
        import torch
        dtypes = {
            "F64": torch.float64, "F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16,
            "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8,
            "U8": torch.uint8, "BOOL": torch.bool,
            "F8_E4M3": torch.float8_e4m3fn, "F8_E5M2": torch.float8_e5m2,
        }
        try:
            return dtypes[name]
        except KeyError as exc:
            raise ValueError(f"暂不支持的 safetensors 数据类型：{name}") from exc
