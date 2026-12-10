"""Training-only per-tensor FP8 linear for Hopper, with BF16 forward/backward outputs."""
from functools import lru_cache
import math

import torch
from torch import nn
from torch.nn import functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:
    @triton.jit
    def _quantize_and_transpose(source, output, transpose, scale,
                                rows: tl.constexpr, columns: tl.constexpr,
                                maximum: tl.constexpr, tile: tl.constexpr):
        r = tl.program_id(0) * tile + tl.arange(0, tile)
        c = tl.program_id(1) * tile + tl.arange(0, tile)
        offsets = r[:, None] * columns + c[None, :]
        active = (r[:, None] < rows) & (c[None, :] < columns)
        values = tl.load(source + offsets, active, 0).to(tl.float32) / tl.load(scale)
        values = tl.maximum(-maximum, tl.minimum(values, maximum))
        tl.store(output + offsets, values, active)
        transpose_offsets = c[:, None] * rows + r[None, :]
        tl.store(transpose + transpose_offsets, tl.trans(values), tl.trans(active))


def quantization_scale(matrix, dtype):
    """Return the dequantization multiplier as one FP32 scalar tensor."""
    minimum, maximum = torch.aminmax(matrix.detach())
    magnitude = torch.maximum(-minimum, maximum).float().clamp_min_(1e-12)
    return magnitude / torch.finfo(dtype).max


def quantized_layouts(matrix, dtype):
    """Quantize once and return row-major and transposed row-major layouts."""
    matrix = matrix.contiguous()
    scale = quantization_scale(matrix, dtype)
    maximum = torch.finfo(dtype).max
    rows, columns = matrix.shape
    if matrix.is_cuda and triton is not None:
        quantized = torch.empty_like(matrix, dtype=dtype)
        transposed = torch.empty((columns, rows), device=matrix.device, dtype=dtype)
        tile = 64
        _quantize_and_transpose[(triton.cdiv(rows, tile), triton.cdiv(columns, tile))](
            matrix, quantized, transposed, scale, rows, columns, maximum, tile,
            num_warps=8,
        )
    else:
        quantized = (matrix.float() / scale).clamp(-maximum, maximum).to(dtype)
        transposed = quantized.T.contiguous()
    return quantized, transposed, scale


def _scaled_mm(left, right, left_scale, right_scale):
    return torch._scaled_mm(left, right, scale_a=left_scale, scale_b=right_scale,
                            out_dtype=torch.bfloat16, use_fast_accum=False)


class _FP8Matmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, matrix, weight):
        x, x_t, x_scale = quantized_layouts(matrix, torch.float8_e4m3fn)
        w, w_t, w_scale = quantized_layouts(weight, torch.float8_e4m3fn)
        result = _scaled_mm(x, w.T, x_scale, w_scale)
        ctx.save_for_backward(x_t, w_t, x_scale, w_scale)
        ctx.input_dtype = matrix.dtype
        ctx.weight_dtype = weight.dtype
        return result

    @staticmethod
    def backward(ctx, output_grad):
        x_t, w_t, x_scale, w_scale = ctx.saved_tensors
        grad, grad_t, grad_scale = quantized_layouts(output_grad, torch.float8_e5m2)
        input_grad = weight_grad = None
        if ctx.needs_input_grad[0]:
            input_grad = _scaled_mm(grad, w_t.T, grad_scale, w_scale).to(ctx.input_dtype)
        if ctx.needs_input_grad[1]:
            weight_grad = _scaled_mm(grad_t, x_t.T, grad_scale, x_scale).to(ctx.weight_dtype)
        return input_grad, weight_grad


@lru_cache(maxsize=None)
def _hopper_or_newer(device):
    return torch.cuda.get_device_capability(device)[0] >= 9


def supports_fp8(input, weight):
    """Hopper scaled GEMM uses aligned rows, input features, and output features."""
    if not input.is_cuda or not hasattr(torch, '_scaled_mm'):
        return False
    if not _hopper_or_newer(input.device):
        return False
    if input.dtype not in (torch.float32, torch.bfloat16) or weight.dtype not in (torch.float32, torch.bfloat16):
        return False
    bf16 = input.dtype == torch.bfloat16 or (torch.is_autocast_enabled('cuda') and
                                            torch.get_autocast_dtype('cuda') == torch.bfloat16)
    rows = math.prod(input.shape[:-1])
    return bf16 and rows > 0 and rows % 16 == 0 and all(size % 16 == 0 for size in weight.shape)


class FP8Linear(nn.Linear):
    """Uses the same weight Parameter, bias and checkpoint schema as nn.Linear."""
    def forward(self, input):
        if not self.training or not torch.is_grad_enabled() or not supports_fp8(input, self.weight):
            return F.linear(input, self.weight, self.bias)
        with torch.autocast('cuda', enabled=False):
            matrix = input.reshape(-1, self.in_features)
            output = _FP8Matmul.apply(matrix, self.weight)
            output = output.reshape(*input.shape[:-1], self.out_features)
            if self.bias is not None:
                output = output + self.bias.to(output.dtype)
            return output
