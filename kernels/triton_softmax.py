import triton
import torch
import triton.language as tl


def next_power_of_2(value: int) -> int:
    """Return the smallest power of two greater than or equal to ``value``."""
    if value <= 0:
        raise ValueError("value must be positive")
    return 1 << (value - 1).bit_length()




@triton.jit
def _softmax_fwd_kernel(
    x_ptr,
    y_ptr,
    stride_xm,
    stride_ym,
    ncols,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    x_row_ptr = x_ptr + row_idx * stride_xm
    y_row_ptr = y_ptr + row_idx * stride_ym
    offset = tl.arange(0, BLOCK_SIZE)
    mask = offset < ncols

    x = tl.load(x_row_ptr + offset, mask=mask, other=-float('inf'))
    x = x.to(tl.float32)
    x_max = tl.max(x, axis=0)
    x = x- x_max
    x = tl.exp(x)
    x_sum = tl.sum(x, axis=0)
    x = x / x_sum
    tl.store(y_row_ptr + offset, x, mask=mask)



def _choose_num_warps(block_size: int) -> int:
    if block_size <= 2048:
        return 4
    return 8



def triton_softmax(x: torch.Tensor, num_warps: int | None = None):

    assert x.is_cuda and x.dtype == torch.float16
    
    assert x.ndim == 2, "Input tensor must be 2D"

    assert x.stride(-1) == 1, "Input tensor must be contiguous in the last dimension"

    nrows, ncols = x.shape
    assert ncols > 0, "Number of columns must be greater than 0"

    y = torch.empty_like(x)

    block_size = triton.next_power_of_2(ncols)

    if num_warps is None:
        num_warps = _choose_num_warps(block_size)

    grid = (nrows,)
    _softmax_fwd_kernel[grid](
        x,
        y,
        x.stride(0),
        y.stride(0),
        ncols,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    return y


def naive_softmax(x: torch.Tensor)->torch.Tensor:
    assert x.is_cuda and x.dtype == torch.float16
    assert x.ndim == 2, "Input tensor must be 2D"
    assert x.stride(-1) == 1, "Input tensor must be contiguous in the last dimension"

    x_max = torch.max(x, dim=-1, keepdim=True).values
    z = x - x_max

    numerator = torch.exp(z)

    denominator = numerator.sum(dim=-1, keepdim=True)

    return numerator / denominator
