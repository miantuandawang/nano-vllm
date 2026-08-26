import argparse
import sys
from pathlib import Path

import torch


# The script is executed by path from the project root. Add the root
# explicitly so the top-level ``kernels`` package is importable regardless of
# the caller's current working directory.
ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kernels.triton_softmax import triton_softmax


def torch_softmax(x: torch.Tensor) -> torch.Tensor:
    torch.cuda.nvtx.range_push("torch_softmax")

    y = torch.softmax(
        x,
        dim=-1,
    )

    torch.cuda.nvtx.range_pop()

    return y


def triton_softmax_profile(x: torch.Tensor) -> torch.Tensor:
    torch.cuda.nvtx.range_push("triton_softmax")

    y = triton_softmax(x)

    torch.cuda.nvtx.range_pop()

    return y


def naive_softmax(x: torch.Tensor) -> torch.Tensor:
    # ---------------------------------------------------------
    # Step 1: Max Reduction
    # ---------------------------------------------------------
    torch.cuda.nvtx.range_push("naive_max")

    x_max = x.max(
        dim=-1,
        keepdim=True,
    ).values

    torch.cuda.nvtx.range_pop()

    # ---------------------------------------------------------
    # Step 2: subtract max
    # ---------------------------------------------------------
    torch.cuda.nvtx.range_push("naive_sub")

    z = x - x_max

    torch.cuda.nvtx.range_pop()

    # ---------------------------------------------------------
    # Step 3: exp
    # ---------------------------------------------------------
    torch.cuda.nvtx.range_push("naive_exp")

    numerator = torch.exp(z)

    torch.cuda.nvtx.range_pop()

    # ---------------------------------------------------------
    # Step 4: Sum Reduction
    # ---------------------------------------------------------
    torch.cuda.nvtx.range_push("naive_sum")

    denominator = numerator.sum(
        dim=-1,
        keepdim=True,
    )

    torch.cuda.nvtx.range_pop()

    # ---------------------------------------------------------
    # Step 5: divide
    # ---------------------------------------------------------
    torch.cuda.nvtx.range_push("naive_div")

    y = numerator / denominator

    torch.cuda.nvtx.range_pop()

    return y


def run_once(
    provider: str,
    x: torch.Tensor,
) -> torch.Tensor:
    if provider == "torch":
        return torch_softmax(x)

    if provider == "triton":
        return triton_softmax_profile(x)

    if provider == "naive":
        return naive_softmax(x)

    raise ValueError(
        f"unknown provider: {provider}"
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--provider",
        choices=[
            "torch",
            "triton",
            "naive",
        ],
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
        "--iters",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=50,
    )

    args = parser.parse_args()

    torch.manual_seed(0)

    device = "cuda"

    x = torch.randn(
        (
            args.rows,
            args.width,
        ),
        device=device,
        dtype=torch.float16,
    )

    print(
        f"provider={args.provider}, "
        f"rows={args.rows}, "
        f"width={args.width}, "
        f"iters={args.iters}"
    )

    print(
        f"GPU: {torch.cuda.get_device_name(0)}"
    )

    # =========================================================
    # 1. Warmup
    #
    # 非常重要：
    # warmup 不进入 Nsight Systems capture。
    #
    # 避免：
    # CUDA lazy initialization
    # allocator initialization
    # 第一次 kernel 初始化
    # 等因素污染 profile。
    # =========================================================

    for _ in range(args.warmup):
        y = run_once(
            args.provider,
            x,
        )

    # 确保 warmup 全部结束
    torch.cuda.synchronize()

    # =========================================================
    # 2. 开始 Nsight Systems capture
    #
    # 对应命令：
    #
    # --capture-range=cudaProfilerApi
    # =========================================================

    torch.cuda.profiler.start()

    # ---------------------------------------------------------
    # 整个测量区间再套一层 NVTX。
    #
    # 后面 nsys stats 可以使用：
    #
    # cuda_gpu_kern_gb_sum:nvtx-name:base
    #
    # 把 NVTX 名称带到 kernel 名称前面。
    # ---------------------------------------------------------

    profile_name = (
        f"{args.provider}"
        f"_r{args.rows}"
        f"_w{args.width}"
    )

    torch.cuda.nvtx.range_push(
        profile_name
    )

    for _ in range(args.iters):
        y = run_once(
            args.provider,
            x,
        )

    torch.cuda.nvtx.range_pop()

    # 必须等 kernel 执行完
    torch.cuda.synchronize()

    # =========================================================
    # 3. 结束 capture
    # =========================================================

    torch.cuda.profiler.stop()

    # 防止 Python 优化掉最后的引用
    _ = y

    print("profile finished")


if __name__ == "__main__":
    main()
