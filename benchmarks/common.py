from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import torch
from transformers import AutoConfig


ROOT = Path(__file__).resolve().parents[1]


def resolve_model_path(path: str | None) -> str:
    if path:
        model_path = Path(path).expanduser()
    elif os.environ.get("MODEL_PATH"):
        model_path = Path(os.environ["MODEL_PATH"]).expanduser()
    else:
        model_path = Path("~/huggingface/Qwen3-0.6B").expanduser()

    if not model_path.is_dir():
        raise FileNotFoundError(
            f"Model directory does not exist: {model_path}"
        )

    return str(model_path)


def parse_dtype(name: str) -> torch.dtype:
    table = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }

    if name not in table:
        raise ValueError(f"Unsupported dtype: {name}")

    return table[name]


def parse_int_list(text: str) -> list[int]:
    return [
        int(x.strip())
        for x in text.split(",")
        if x.strip()
    ]


def percentile(values: list[float], q: float) -> float:
    values = sorted(values)
    index = int(round((len(values) - 1) * q))
    return values[index]


@torch.inference_mode()
def cuda_benchmark(
    fn,
    warmup: int = 20,
    repeat: int = 100,
) -> dict:
    # torch.compile / Triton compilation must not enter timing.
    for _ in range(warmup):
        fn()

    torch.cuda.synchronize()

    starts = [
        torch.cuda.Event(enable_timing=True)
        for _ in range(repeat)
    ]

    ends = [
        torch.cuda.Event(enable_timing=True)
        for _ in range(repeat)
    ]

    for start, end in zip(starts, ends):
        start.record()
        fn()
        end.record()

    torch.cuda.synchronize()

    times_ms = [
        start.elapsed_time(end)
        for start, end in zip(starts, ends)
    ]

    return {
        "p50_ms": percentile(times_ms, 0.50),
        "p95_ms": percentile(times_ms, 0.95),
        "min_ms": min(times_ms),
        "max_ms": max(times_ms),
        "mean_ms": sum(times_ms) / len(times_ms),
    }


def get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def runtime_metadata(
    model_path: str,
    dtype: torch.dtype,
) -> dict:
    config = AutoConfig.from_pretrained(model_path)

    return {
        "git_commit": get_git_commit(),
        "model": model_path,
        "model_type": config.model_type,
        "dtype": str(dtype),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": ".".join(
            map(
                str,
                torch.cuda.get_device_capability(0),
            )
        ),
    }


def save_json(path: str | Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(f"[saved] {path}")