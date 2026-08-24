from __future__ import annotations

import platform
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "env"

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


def run(args):
    try:
        result = subprocess.run(
            args,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )

        return result.stdout

    except FileNotFoundError:
        return f"{args[0]}: NOT FOUND\n"


def save(name, content):
    path = OUT / name

    path.write_text(
        content,
        encoding="utf-8",
    )

    print(f"[saved] {path}")


save(
    "git-commit.txt",
    run(
        [
            "git",
            "rev-parse",
            "HEAD",
        ]
    )
    + run(
        [
            "git",
            "branch",
            "--show-current",
        ]
    )
    + run(
        [
            "git",
            "status",
            "--short",
        ]
    ),
)

save(
    "pip-freeze.txt",
    run(
        [
            sys.executable,
            "-m",
            "pip",
            "freeze",
        ]
    ),
)

save(
    "nvidia-smi.txt",
    run(["nvidia-smi"]),
)

save(
    "nvcc.txt",
    run(
        [
            "nvcc",
            "--version",
        ]
    ),
)

save(
    "nsys.txt",
    run(
        [
            "nsys",
            "--version",
        ]
    ),
)


runtime = []

runtime.append(
    f"python={sys.version}\n"
)

runtime.append(
    f"platform={platform.platform()}\n"
)

try:
    import torch

    runtime.append(
        f"torch={torch.__version__}\n"
    )

    runtime.append(
        f"torch_cuda={torch.version.cuda}\n"
    )

    runtime.append(
        "cuda_available="
        f"{torch.cuda.is_available()}\n"
    )

    if torch.cuda.is_available():
        device = torch.cuda.current_device()

        runtime.append(
            "gpu="
            f"{torch.cuda.get_device_name(device)}\n"
        )

        runtime.append(
            "compute_capability="
            f"{torch.cuda.get_device_capability(device)}\n"
        )

except Exception as exc:
    runtime.append(
        f"torch_error={exc!r}\n"
    )


try:
    import triton

    runtime.append(
        f"triton={triton.__version__}\n"
    )

except Exception as exc:
    runtime.append(
        f"triton_error={exc!r}\n"
    )


try:
    import transformers

    runtime.append(
        "transformers="
        f"{transformers.__version__}\n"
    )

except Exception as exc:
    runtime.append(
        f"transformers_error={exc!r}\n"
    )


try:
    import flash_attn

    runtime.append(
        "flash_attn="
        f"{flash_attn.__version__}\n"
    )

except Exception as exc:
    runtime.append(
        f"flash_attn_error={exc!r}\n"
    )


save(
    "runtime.txt",
    "".join(runtime),
)