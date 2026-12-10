"""Bias-free, scale-free RMSNorm for contiguous BF16 CUDA activations."""

import torch
import triton
import triton.language as tl


# ANVIL2 uses float32 machine epsilon, exactly representable in BF16.
BF16_EPS = torch.finfo(torch.float32).eps
ROWS_PER_PROGRAM = 4


@triton.jit
def _forward(X, Y, Rstd, rows, width: tl.constexpr, padded_width: tl.constexpr,
             row_block: tl.constexpr, eps: tl.constexpr):
    row = tl.program_id(0) * row_block + tl.arange(0, row_block)
    col = tl.arange(0, padded_width)
    index = row[:, None] * width + col[None, :]
    mask = (row[:, None] < rows) & (col[None, :] < width)
    x = tl.load(X + index, mask, 0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) / width + eps)
    tl.store(Y + index, x * rstd[:, None], mask)
    tl.store(Rstd + row, rstd, row < rows)


@triton.jit
def _backward(X, Dy, Rstd, Dx, rows, width: tl.constexpr,
              padded_width: tl.constexpr, row_block: tl.constexpr):
    row = tl.program_id(0) * row_block + tl.arange(0, row_block)
    col = tl.arange(0, padded_width)
    index = row[:, None] * width + col[None, :]
    mask = (row[:, None] < rows) & (col[None, :] < width)
    x = tl.load(X + index, mask, 0).to(tl.float32)
    dy = tl.load(Dy + index, mask, 0).to(tl.float32)
    rstd = tl.load(Rstd + row, row < rows, 0)
    normalized = x * rstd[:, None]
    projection = tl.sum(dy * normalized, axis=1) / width
    tl.store(Dx + index, (dy - normalized * projection[:, None]) * rstd[:, None], mask)


def launch_forward(x, output_dtype):
    width = x.shape[-1]
    rows = x.numel() // width
    result = torch.empty_like(x, dtype=output_dtype)
    rstd = torch.empty(rows, device=x.device, dtype=torch.float32)
    _forward[(triton.cdiv(rows, ROWS_PER_PROGRAM),)](
        x, result, rstd, rows, width, triton.next_power_of_2(width), ROWS_PER_PROGRAM,
        BF16_EPS, num_warps=4,
    )
    return result, rstd


def launch_backward(x, dy, rstd, output_dtype):
    width = x.shape[-1]
    rows = x.numel() // width
    result = torch.empty_like(x, dtype=output_dtype)
    _backward[(triton.cdiv(rows, ROWS_PER_PROGRAM),)](
        x, dy.contiguous(), rstd, result, rows, width, triton.next_power_of_2(width),
        ROWS_PER_PROGRAM, num_warps=4,
    )
    return result


class _Norm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        output, rstd = launch_forward(x, x.dtype)
        ctx.save_for_backward(x, rstd)
        return output

    @staticmethod
    def backward(ctx, upstream):
        x, rstd = ctx.saved_tensors
        return launch_backward(x, upstream, rstd, x.dtype)


def norm(x):
    if (x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous()
            and x.numel() and x.shape[-1] <= 1024):
        return _Norm.apply(x)
    return torch.nn.functional.rms_norm(x, (x.shape[-1],), eps=BF16_EPS)
