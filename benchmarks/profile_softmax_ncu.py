import argparse
import sys
from pathlib import Path

import torch

# When this file is executed by path (``python benchmarks/...py``), Python
# adds ``benchmarks/`` rather than the repository root to ``sys.path``.
# Add the root explicitly so the flat source packages remain importable.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from kernels.triton_softmax import triton_softmax


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--provider",
        choices=["torch", "triton"],
        required=True,
    )

    parser.add_argument(
        "--rows",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--width",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=50,
    )

    args = parser.parse_args()

    torch.manual_seed(0)

    x = torch.randn(
        (args.rows, args.width),
        device="cuda",
        dtype=torch.float16,
    )

    if args.provider == "torch":
        def fn():
            return torch.softmax(
                x,
                dim=-1,
            )

    else:
        def fn():
            return triton_softmax(x)

    # =========================================================
    # 1. Warmup
    #
    # 非常重要：
    # - Triton compilation 必须在 NCU profiling range 外完成
    # - CUDA context 初始化也尽量提前完成
    # =========================================================

    for _ in range(args.warmup):
        y = fn()

    torch.cuda.synchronize()

    # =========================================================
    # 2. NVTX range
    #
    # NCU 只 profile 这个范围中的一次 kernel launch
    # =========================================================

    range_name = (
        f"{args.provider}_"
        f"r{args.rows}_"
        f"w{args.width}"
    )

    torch.cuda.nvtx.range_push(range_name)

    y = fn()

    torch.cuda.synchronize()

    torch.cuda.nvtx.range_pop()

    # 防止结果被无意丢弃
    print(
        f"provider={args.provider}, "
        f"shape={tuple(x.shape)}, "
        f"sum={y[0].float().sum().item():.6f}"
    )


if __name__ == "__main__":
    main()
