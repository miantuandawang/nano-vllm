import torch
import triton
import triton.language as tl


def _check_block_size(block_size: int):
    assert block_size > 0
    assert block_size & (block_size - 1) == 0, \
        "BLOCK_SIZE must be a power of two"


@triton.jit
def _vector_add_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    # 当前 Triton program 的 ID
    pid = tl.program_id(axis=0)

    # 当前 program 负责的数据起点
    block_start = pid * BLOCK_SIZE

    # 当前 program 要处理的所有元素索引
    offsets = block_start + tl.arange(0, BLOCK_SIZE)

    # 防止最后一个 program 越界
    mask = offsets < n_elements

    # 从 global memory 读取
    x = tl.load(
        x_ptr + offsets,
        mask=mask,
    )

    y = tl.load(
        y_ptr + offsets,
        mask=mask,
    )

    # element-wise add
    out = x + y

    # 写回 global memory
    tl.store(
        out_ptr + offsets,
        out,
        mask=mask,
    )


def triton_vector_add(
    x: torch.Tensor,
    y: torch.Tensor,
    out: torch.Tensor | None = None,
    block_size: int = 256,
):
    assert x.is_cuda
    assert y.is_cuda
    assert x.shape == y.shape
    assert x.dtype == y.dtype
    assert x.is_contiguous()
    assert y.is_contiguous()

    _check_block_size(block_size)

    if out is None:
        out = torch.empty_like(x)

    n_elements = x.numel()

    assert n_elements > 0

    grid = (
        triton.cdiv(n_elements, block_size),
    )

    _vector_add_kernel[grid](
        x,
        y,
        out,
        n_elements,
        BLOCK_SIZE=block_size,
    )

    return out



@triton.jit
def _sum_stage_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)

    offsets = (
        pid * BLOCK_SIZE
        + tl.arange(0, BLOCK_SIZE)
    )

    mask = offsets < n_elements

    x = tl.load(
        x_ptr + offsets,
        mask=mask,

        # 非法位置对于 SUM 必须视为 0
        other=0.0,
    )

    # reduction 建议使用 FP32 accumulator
    x = x.to(tl.float32)

    value = tl.sum(
        x,
        axis=0,
    )

    tl.store(
        out_ptr + pid,
        value,
    )


def _make_reduction_workspace(
    n_elements: int,
    device,
    block_size: int,
):
    workspace = []

    n = n_elements

    while n > 1:
        n_out = triton.cdiv(
            n,
            block_size,
        )

        workspace.append(
            torch.empty(
                n_out,
                device=device,
                dtype=torch.float32,
            )
        )

        n = n_out

    return workspace


def triton_sum(
    x: torch.Tensor,
    block_size: int = 1024,
    workspace=None,
):
    assert x.is_cuda
    assert x.is_contiguous()
    assert x.numel() > 0

    _check_block_size(block_size)

    # 即使只有一个元素，SUM 的结果也必须保持 FP32。
    # 否则不会进入归约 kernel，直接返回 x[0] 会保留输入 dtype。
    if x.numel() == 1:
        return x.reshape(-1)[0].to(torch.float32)
    
    

    if workspace is None:
        workspace = _make_reduction_workspace(
            x.numel(),
            x.device,
            block_size,
        )

    current = x
    current_n = x.numel()

    for output in workspace:
        grid = (
            triton.cdiv(
                current_n,
                block_size,
            ),
        )

        _sum_stage_kernel[grid](
            current,
            output,
            current_n,
            BLOCK_SIZE=block_size,
        )

        current = output
        current_n = output.numel()

    return current[0]


def make_sum_workspace(
    x: torch.Tensor,
    block_size: int = 1024,
):
    return _make_reduction_workspace(
        x.numel(),
        x.device,
        block_size,
    )



@triton.jit
def _max_stage_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)

    offsets = ( pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE) )

    mask = offsets < n_elements

    x = tl.load( x_ptr + offsets, mask=mask, other=float('-inf') )

    x = x.to(tl.float32)

    value = tl.max( x, axis=0 )

    tl.store( out_ptr + pid, value )


def triton_max(
    x: torch.Tensor,
    block_size: int = 1024,
    workspace=None,
):
    assert x.is_cuda
    assert x.is_contiguous()
    assert x.numel() > 0

    _check_block_size(block_size)
    if x.numel() == 1:
        return x.reshape(-1)[0].to(torch.float32)


    if workspace is None:
        workspace = make_max_workspace(
            x.numel(),
            x.device,
            block_size,
        )

    current = x
    current_n = x.numel()

    for output in workspace:
        grid = (
            triton.cdiv(
                current_n,
                block_size,
            ),
        )

        _max_stage_kernel[grid](
            current,
            output,
            current_n,
            BLOCK_SIZE=block_size,
        )

        current = output
        current_n = output.numel()

    return current[0]


def make_max_workspace(
    n_elements: int,
    device,
    block_size: int,
):
    return _make_reduction_workspace(
        n_elements,
        device,
        block_size,
    )