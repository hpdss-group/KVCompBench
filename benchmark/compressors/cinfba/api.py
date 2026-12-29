"""c∞ba (cinfba) codec plugin API.

Encoding is GPU-only and is implemented by the Triton backend in
``benchmark_backend.py``.  This module exposes the reference CPU decoder for
the batched row-major v2 container; it is used by diagnostics and unit tests,
not by the GPU-GPU performance route.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


def _container():
    name = "_cinfba_container_v2_module"
    module = sys.modules.get(name)
    if module is None:
        path = Path(__file__).resolve().with_name("container_v2.py")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return module


def compress(raw, metadata=None):
    raise NotImplementedError(
        "cinfba CPU encoding has been removed; use the GPU-GPU benchmark route")


def decompress(packet, expected_bytes, metadata=None):
    dtype = (metadata or {}).get("dtype", "bf16")
    if dtype not in ("bf16", "fp8_e4m3fn", "fp8_e5m2"):
        raise ValueError("Unsupported cinfba dtype")
    if not isinstance(packet, (bytes, bytearray, memoryview)):
        raise TypeError("cinfba expects bytes-like input")
    size = expected_bytes if dtype == "bf16" else expected_bytes + expected_bytes % 2
    return _container().decode_v2(packet, size)[:expected_bytes]
