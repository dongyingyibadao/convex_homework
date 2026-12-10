"""Fuse ANVIL2 FP32 RMS normalization and interleaved rotation."""

import torch
import triton
import triton.language as tl


EPSILON = torch.finfo(torch.float32).eps
TILE_ROWS = 16


@triton.jit
def _base(row, context: tl.constexpr, heads: tl.constexpr, bs: tl.constexpr,
          ts: tl.constexpr, hs: tl.constexpr):
    token = row // heads
    return token // context * bs + token % context * ts + row % heads * hs


@triton.jit
def _factors(cosine, sine, row, column, live, context: tl.constexpr, heads: tl.constexpr,
             time_stride: tl.constexpr, head_stride: tl.constexpr, rotary_width: tl.constexpr):
    base = row // heads % context * time_stride + row % heads * head_stride
    offset = base[:, None] + column[None, :] // 2
    rotate = live[:, None] & (column[None, :] < rotary_width)
    cos = tl.load(cosine + offset, rotate, 0).to(tl.float32)
    sin = tl.load(sine + offset, rotate, 0).to(tl.float32)
    return tl.where(rotate, cos, 1.0), tl.where((column & 1)[None, :] == 0, sin, -sin)


@triton.jit
def _forward(X, Cosine, Sine, Output, Inv, rows, context: tl.constexpr, heads: tl.constexpr,
             xb: tl.constexpr, xt: tl.constexpr, xh: tl.constexpr,
             time_stride: tl.constexpr, head_stride: tl.constexpr,
             width: tl.constexpr, output_width: tl.constexpr, rotary_width: tl.constexpr,
             eps: tl.constexpr, tile_rows: tl.constexpr):
    row = tl.program_id(0) * tile_rows + tl.arange(0, tile_rows)
    column = tl.arange(0, output_width)
    live = row < rows
    start = _base(row, context, heads, xb, xt, xh)[:, None]
    valid_input = live[:, None] & (column[None, :] < width)
    value = tl.load(X + start + column[None, :], valid_input, 0).to(tl.float32)
    inverse = tl.rsqrt(tl.sum(value * value, axis=1) / width + eps)
    paired = tl.load(X + start + (column ^ 1)[None, :], valid_input, 0).to(tl.float32)
    cos, signed_sin = _factors(Cosine, Sine, row, column, live, context, heads,
                               time_stride, head_stride, rotary_width)
    result = (value * inverse[:, None]) * cos + (paired * inverse[:, None]) * signed_sin
    tl.store(Output + row[:, None] * output_width + column[None, :], result, live[:, None])
    tl.store(Inv + row, inverse, live)


@triton.jit
def _backward(X, Cosine, Sine, Inv, Dy, Dx, rows, context: tl.constexpr, heads: tl.constexpr,
              xb: tl.constexpr, xt: tl.constexpr, xh: tl.constexpr, db: tl.constexpr,
              dt: tl.constexpr, dh: tl.constexpr, dc: tl.constexpr,
              time_stride: tl.constexpr, head_stride: tl.constexpr,
              width: tl.constexpr, rotary_width: tl.constexpr, tile_rows: tl.constexpr):
    row = tl.program_id(0) * tile_rows + tl.arange(0, tile_rows)
    column = tl.arange(0, width)
    live = row < rows
    x_start = _base(row, context, heads, xb, xt, xh)[:, None]
    dy_start = _base(row, context, heads, db, dt, dh)[:, None]
    value = tl.load(X + x_start + column[None, :], live[:, None], 0).to(tl.float32)
    grad = tl.load(Dy + dy_start + column[None, :] * dc, live[:, None], 0).to(tl.float32)
    other = tl.load(Dy + dy_start + (column ^ 1)[None, :] * dc, live[:, None], 0).to(tl.float32)
    cos, signed_sin = _factors(Cosine, Sine, row, column, live, context, heads,
                               time_stride, head_stride, rotary_width)
    unrotated = grad * cos - other * signed_sin
    inverse = tl.load(Inv + row, live, 0)[:, None]
    normalized = value * inverse
    projection = tl.sum(normalized * unrotated, axis=1)[:, None] / width
    tl.store(Dx + row[:, None] * width + column[None, :],
             (unrotated - normalized * projection) * inverse, live[:, None])


def _dimensions(x, cosine):
    batch, context, heads, width = x.shape
    return (
        batch * context * heads, context, heads, width, 2 * cosine.size(-1),
        cosine.stride(1), 0 if cosine.size(2) == 1 else cosine.stride(2),
    )


def launch_forward(x, cosine, sine, output_width, output_dtype):
    rows, context, heads, width, rotary_width, time_stride, head_stride = _dimensions(x, cosine)
    output = torch.empty((*x.shape[:-1], output_width), dtype=output_dtype, device=x.device)
    inverse = torch.empty(rows, dtype=torch.float32, device=x.device)
    _forward[(triton.cdiv(rows, TILE_ROWS),)](
        x, cosine, sine, output, inverse, rows, context, heads, *x.stride()[:3], time_stride, head_stride,
        width, output_width, rotary_width, EPSILON, TILE_ROWS, num_warps=4, enable_fp_fusion=False,
    )
    return output, inverse


def launch_backward(x, cosine, sine, inverse, dy, output_dtype):
    rows, context, heads, width, rotary_width, time_stride, head_stride = _dimensions(x, cosine)
    dx = torch.empty(x.shape, dtype=output_dtype, device=x.device)
    _backward[(triton.cdiv(rows, TILE_ROWS),)](
        x, cosine, sine, inverse, dy, dx, rows, context, heads, *x.stride()[:3], *dy.stride(),
        time_stride, head_stride, width, rotary_width, TILE_ROWS, num_warps=4, enable_fp_fusion=False,
    )
    return dx


class _Rotary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cosine, sine, output_width):
        output, inverse = launch_forward(x, cosine, sine, output_width, x.dtype)
        ctx.save_for_backward(x, cosine, sine, inverse)
        return output

    @staticmethod
    def backward(ctx, dy):
        x, cosine, sine, inverse = ctx.saved_tensors
        return launch_backward(x, cosine, sine, inverse, dy, x.dtype), None, None, None


def rotary(x, cosine, sine, output_width):
    """Use the fused form for BF16 attention heads of width 64 or 128."""
    if (not x.is_cuda or x.ndim != 4 or cosine.ndim != 4 or x.dtype != torch.bfloat16 or x.stride(-1) != 1
            or not x.numel() or x.size(-1) not in (64, 128) or output_width not in (64, 128)
            or output_width < x.size(-1) or cosine.size(-1) != 32):
        return None
    if (sine.shape != cosine.shape or sine.stride() != cosine.stride() or cosine.stride(-1) != 1
            or cosine.shape[:2] != (1, x.size(1)) or cosine.size(2) not in (1, x.size(2))
            or any(z.device != x.device or z.requires_grad for z in (cosine, sine))):
        return None
    return _Rotary.apply(x, cosine, sine, output_width)
