import argparse
import sys
from pathlib import Path

import torch


# ============================================================
# Make project root importable
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from kernels.triton_softmax import triton_softmax


# ============================================================
# Providers
# ============================================================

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
    # --------------------------------------------------------
    # Max
    # --------------------------------------------------------

    torch.cuda.nvtx.range_push("naive_max")

    x_max = x.max(
        dim=-1,
        keepdim=True,
    ).values

    torch.cuda.nvtx.range_pop()

    # --------------------------------------------------------
    # Sub
    # --------------------------------------------------------

    torch.cuda.nvtx.range_push("naive_sub")

    z = x - x_max

    torch.cuda.nvtx.range_pop()

    # --------------------------------------------------------
    # Exp
    # --------------------------------------------------------

    torch.cuda.nvtx.range_push("naive_exp")

    numerator = torch.exp(z)

    torch.cuda.nvtx.range_pop()

    # --------------------------------------------------------
    # Sum
    # --------------------------------------------------------

    torch.cuda.nvtx.range_push("naive_sum")

    denominator = numerator.sum(
        dim=-1,
        keepdim=True,
    )

    torch.cuda.nvtx.range_pop()

    # --------------------------------------------------------
    # Divide
    # --------------------------------------------------------

    torch.cuda.nvtx.range_push("naive_div")

    y = numerator / denominator

    torch.cuda.nvtx.range_pop()

    return y


def run_provider(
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
        f"Unknown provider: {provider}"
    )


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--provider",
        required=True,
        choices=[
            "torch",
            "triton",
            "naive",
        ],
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

    parser.add_argument(
        "--iters",
        type=int,
        default=10,
    )

    args = parser.parse_args()

    torch.manual_seed(0)

    # --------------------------------------------------------
    # Input
    # --------------------------------------------------------

    x = torch.randn(
        (
            args.rows,
            args.width,
        ),
        device="cuda",
        dtype=torch.float16,
    )

    print(
        f"provider={args.provider} "
        f"rows={args.rows} "
        f"width={args.width}"
    )

    print(
        f"GPU={torch.cuda.get_device_name(0)}"
    )

    # ========================================================
    # Warmup
    #
    # Triton compilation / autotune 必须发生在 profiler 开始前。
    #
    # Torch CUDA initialization 也必须发生在这里。
    # ========================================================

    for _ in range(args.warmup):
        y = run_provider(
            args.provider,
            x,
        )

    torch.cuda.synchronize()

    # ========================================================
    # Begin Nsight Systems capture
    # ========================================================

    torch.cuda.profiler.start()

    group_name = (
        f"{args.provider}"
        f"_r{args.rows}"
        f"_w{args.width}"
    )

    torch.cuda.nvtx.range_push(
        group_name
    )

    # --------------------------------------------------------
    # 不要在每次 iteration 后 synchronize。
    #
    # 否则会人为改变正常 GPU launch 行为。
    # --------------------------------------------------------

    for _ in range(args.iters):
        y = run_provider(
            args.provider,
            x,
        )

    torch.cuda.nvtx.range_pop()

    # --------------------------------------------------------
    # 所有 GPU kernel 必须完成后再结束 capture
    # --------------------------------------------------------

    torch.cuda.synchronize()

    torch.cuda.profiler.stop()

    # 保留引用
    _ = y

    print(
        f"finished {group_name}"
    )


if __name__ == "__main__":
    main()