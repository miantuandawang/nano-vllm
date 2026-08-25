import argparse

import torch


VALID_SIZES = [
    65536,
    262144,
]


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--n",
        type=int,
        required=True,
        choices=VALID_SIZES,
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--iters",
        type=int,
        default=10,
    )

    args = parser.parse_args()

    device = "cuda"
    dtype = torch.float16

    torch.manual_seed(0)

    # --------------------------------------------------------
    # Input allocation
    #
    # 在 profiling 区域之外完成：
    # - tensor allocation
    # - random initialization
    # --------------------------------------------------------

    x = torch.randn(
        args.n,
        device=device,
        dtype=dtype,
    )

    # --------------------------------------------------------
    # Warmup
    #
    # 目的：
    # - CUDA context 已经初始化
    # - PyTorch kernel 已经加载
    # - allocator 已经热身
    #
    # warmup 不进入 Nsight capture region
    # --------------------------------------------------------

    for _ in range(args.warmup):
        torch.max(x)

    torch.cuda.synchronize()

    label = f"torch_max_n{args.n}"

    print("=" * 60)
    print("Torch Max Nsight Systems Profile")
    print("=" * 60)
    print(f"N       : {args.n}")
    print(f"dtype   : {dtype}")
    print(f"warmup  : {args.warmup}")
    print(f"iters   : {args.iters}")
    print("=" * 60)

    # --------------------------------------------------------
    # Nsight Systems capture region
    #
    # 配合：
    #
    # --capture-range=cudaProfilerApi
    #
    # Nsight Systems 只记录这里面的 CUDA activity。
    # --------------------------------------------------------

    with torch.cuda.profiler.profile():

        torch.cuda.nvtx.range_push(
            label
        )

        for _ in range(args.iters):
            torch.max(x)

        # 保证所有 kernel 在 profiler stop 前完成
        torch.cuda.synchronize()

        torch.cuda.nvtx.range_pop()

    print()
    print("Profile region finished.")
    print(
        "Expected torch.max calls:",
        args.iters,
    )


if __name__ == "__main__":
    main()