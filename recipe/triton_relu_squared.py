"""Fused ReLU-squared forward and backward for contiguous BF16 CUDA tensors."""

import torch
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl


BLOCK_SIZE = 4096
NUM_WARPS = 4


@triton.jit
def _forward(Input, Output, count, block: tl.constexpr):
    indices = tl.program_id(0) * block + tl.arange(0, block)
    mask = indices < count
    value = tl.load(Input + indices, mask, other=0).to(tl.float32)
    # ReLU selects a BF16 value or zero, so it is exact before the square.
    positive = tl.where(value <= 0.0, 0.0, value)
    squared = (positive * positive).to(tl.bfloat16, fp_downcast_rounding="rtne")
    tl.store(Output + indices, squared, mask)


@triton.jit
def _backward(Input, GradOutput, GradInput, count, block: tl.constexpr):
    indices = tl.program_id(0) * block + tl.arange(0, block)
    mask = indices < count
    value = tl.load(Input + indices, mask, other=0).to(tl.float32)
    grad = tl.load(GradOutput + indices, mask, other=0).to(tl.float32)
    # Eager PowBackward forms the factor 2 * relu(x) in BF16 before multiplying.
    doubled = (2.0 * value).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
    result = tl.where(value <= 0.0, 0.0, grad * doubled).to(tl.bfloat16, fp_downcast_rounding="rtne")
    tl.store(GradInput + indices, result, mask)


def launch_forward(x):
    count = x.numel()
    output = torch.empty_like(x)
    _forward[(triton.cdiv(count, BLOCK_SIZE),)](x, output, count, BLOCK_SIZE, num_warps=NUM_WARPS)
    return output


def launch_backward(x, upstream):
    count = x.numel()
    grad_input = torch.empty_like(x)
    _backward[(triton.cdiv(count, BLOCK_SIZE),)](
        x, upstream.contiguous(), grad_input, count, BLOCK_SIZE, num_warps=NUM_WARPS,
    )
    return grad_input


class _ReLUSquared(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return launch_forward(x)

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream):
        (x,) = ctx.saved_tensors
        return launch_backward(x, upstream)


def relu_squared(x):
    if x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous() and x.numel() > 0:
        return _ReLUSquared.apply(x)
    return x.relu().square()
