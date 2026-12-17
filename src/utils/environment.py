"""Runtime environment inspection utilities for CVER smoke tests."""

from __future__ import annotations

import os
import platform
import shutil
from importlib import metadata
from pathlib import Path
from typing import Any

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _package_version(distribution_name: str) -> str | None:
    try:
        return metadata.version(distribution_name)
    except metadata.PackageNotFoundError:
        return None


def resolve_cver_root() -> Path:
    """Return CVER_ROOT when set, otherwise the root inferred from this file."""
    value = os.environ.get("CVER_ROOT")
    return Path(value).expanduser().resolve() if value else PROJECT_ROOT


def require_hf_home() -> Path:
    """Return a configured HF_HOME or fail before any model is downloaded."""
    value = os.environ.get("HF_HOME")
    if not value:
        raise RuntimeError(
            "HF_HOME is not set. Set it to a data-disk directory before loading "
            "Hugging Face models (for example, /root/autodl-tmp/huggingface)."
        )
    path = Path(value).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def collect_environment() -> dict[str, Any]:
    """Collect a JSON-serializable environment report without changing settings."""
    cver_root = resolve_cver_root()
    disk_path = cver_root if cver_root.exists() else Path.cwd()
    disk = shutil.disk_usage(disk_path)
    cuda_available = torch.cuda.is_available()

    gpu_name: str | None = None
    total_vram_bytes: int | None = None
    bf16_supported = False
    if cuda_available:
        properties = torch.cuda.get_device_properties(0)
        gpu_name = torch.cuda.get_device_name(0)
        total_vram_bytes = int(properties.total_memory)
        bf16_supported = bool(torch.cuda.is_bf16_supported())

    hf_home = os.environ.get("HF_HOME")
    cver_root_env = os.environ.get("CVER_ROOT")
    return {
        "python_version": platform.python_version(),
        "pytorch_version": _package_version("torch"),
        "torchvision_version": _package_version("torchvision"),
        "transformers_version": _package_version("transformers"),
        "accelerate_version": _package_version("accelerate"),
        "cuda_available": cuda_available,
        "torch_cuda_version": torch.version.cuda,
        "gpu_name": gpu_name,
        "total_vram_bytes": total_vram_bytes,
        "total_vram_gib": (
            round(total_vram_bytes / 1024**3, 2)
            if total_vram_bytes is not None
            else None
        ),
        "bf16_supported": bf16_supported,
        "hf_home": str(Path(hf_home).expanduser().resolve()) if hf_home else None,
        "cver_root": (
            str(Path(cver_root_env).expanduser().resolve())
            if cver_root_env
            else str(cver_root)
        ),
        "cver_root_from_environment": cver_root_env is not None,
        "disk_path": str(disk_path.resolve()),
        "disk_free_bytes": int(disk.free),
        "disk_free_gib": round(disk.free / 1024**3, 2),
    }
