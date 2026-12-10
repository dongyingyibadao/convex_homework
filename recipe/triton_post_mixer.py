"""Fuse the ANVIL2 post-loop residual mix at the course model's BF16 geometry."""

import torch
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl


SOURCES = 10
GROUPS = 12
CHANNELS = 64
WIDTH = GROUPS * CHANNELS
FORWARD_TILE = 512
BACKWARD_GROUP_TILE = 16
NUM_WARPS = 4


@triton.jit
def _bf16(x):
    return x.to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)


@triton.jit
def _add_source(value, Source, Coefficients, Deltas, coef, group, offset, valid, groups: tl.constexpr):
    coefficient = tl.load(Coefficients + coef, valid, 0).to(tl.float32)
    delta = tl.load(Deltas + coef * groups + group, valid, 0).to(tl.float32)
    gain = _bf16(coefficient + delta)
    source = tl.load(Source + offset, valid, 0).to(tl.float32)
    return _bf16(value + _bf16(source * gain))


@triton.jit
def _forward(Base, Coefficients, Deltas, Out,
             S0, S1, S2, S3, S4, S5, S6, S7, S8, S9,
             rows, sources_count: tl.constexpr, groups: tl.constexpr, channels: tl.constexpr,
             tile: tl.constexpr):
    width: tl.constexpr = groups * channels
    offset = tl.program_id(0) * tile + tl.arange(0, tile)
    row = offset // width
    group = offset % width // channels
    valid = row < rows
    coef = row * sources_count
    value = tl.load(Base + offset, valid, 0).to(tl.float32)
    value = _add_source(value, S0, Coefficients, Deltas, coef + 0, group, offset, valid, groups)
    value = _add_source(value, S1, Coefficients, Deltas, coef + 1, group, offset, valid, groups)
    value = _add_source(value, S2, Coefficients, Deltas, coef + 2, group, offset, valid, groups)
    value = _add_source(value, S3, Coefficients, Deltas, coef + 3, group, offset, valid, groups)
    value = _add_source(value, S4, Coefficients, Deltas, coef + 4, group, offset, valid, groups)
    value = _add_source(value, S5, Coefficients, Deltas, coef + 5, group, offset, valid, groups)
    value = _add_source(value, S6, Coefficients, Deltas, coef + 6, group, offset, valid, groups)
    value = _add_source(value, S7, Coefficients, Deltas, coef + 7, group, offset, valid, groups)
    value = _add_source(value, S8, Coefficients, Deltas, coef + 8, group, offset, valid, groups)
    value = _add_source(value, S9, Coefficients, Deltas, coef + 9, group, offset, valid, groups)
    tl.store(Out + offset, value, valid)


@triton.jit
def _source_grad(Source, Dsource, Coefficients, Deltas, Ddeltas, dy,
                 coef, group, offset, valid, groups: tl.constexpr):
    delta_index = coef * groups + group
    coefficient = tl.load(Coefficients + coef, valid, 0).to(tl.float32)
    delta = tl.load(Deltas + delta_index, valid, 0).to(tl.float32)
    gain = _bf16(coefficient + delta)
    tl.store(Dsource + offset, _bf16(dy * gain[:, None]), valid[:, None])

    source = tl.load(Source + offset, valid[:, None], 0).to(tl.float32)
    # Eager MulBackward rounds the channel products before SumBackward.
    group_grad = tl.sum(_bf16(dy * source), axis=1)
    tl.store(Ddeltas + delta_index, group_grad.to(tl.bfloat16, fp_downcast_rounding="rtne"), valid)


@triton.jit
def _backward(Dy, Coefficients, Deltas, Ddeltas,
              S0, S1, S2, S3, S4, S5, S6, S7, S8, S9,
              DS0, DS1, DS2, DS3, DS4, DS5, DS6, DS7, DS8, DS9,
              rows, sources_count: tl.constexpr, groups: tl.constexpr, channels: tl.constexpr,
              group_tile: tl.constexpr):
    row_group = tl.program_id(0) * group_tile + tl.arange(0, group_tile)
    row = row_group // groups
    group = row_group % groups
    channel = tl.arange(0, channels)
    valid = row < rows
    offset = row_group[:, None] * channels + channel[None, :]
    dy = tl.load(Dy + offset, valid[:, None], 0).to(tl.float32)
    coef = row * sources_count
    _source_grad(S0, DS0, Coefficients, Deltas, Ddeltas, dy, coef + 0, group, offset, valid, groups)
    _source_grad(S1, DS1, Coefficients, Deltas, Ddeltas, dy, coef + 1, group, offset, valid, groups)
    _source_grad(S2, DS2, Coefficients, Deltas, Ddeltas, dy, coef + 2, group, offset, valid, groups)
    _source_grad(S3, DS3, Coefficients, Deltas, Ddeltas, dy, coef + 3, group, offset, valid, groups)
    _source_grad(S4, DS4, Coefficients, Deltas, Ddeltas, dy, coef + 4, group, offset, valid, groups)
    _source_grad(S5, DS5, Coefficients, Deltas, Ddeltas, dy, coef + 5, group, offset, valid, groups)
    _source_grad(S6, DS6, Coefficients, Deltas, Ddeltas, dy, coef + 6, group, offset, valid, groups)
    _source_grad(S7, DS7, Coefficients, Deltas, Ddeltas, dy, coef + 7, group, offset, valid, groups)
    _source_grad(S8, DS8, Coefficients, Deltas, Ddeltas, dy, coef + 8, group, offset, valid, groups)
    _source_grad(S9, DS9, Coefficients, Deltas, Ddeltas, dy, coef + 9, group, offset, valid, groups)


def _launch_forward(base, coefficients, deltas, sources):
    output = torch.empty_like(base)
    _forward[(triton.cdiv(base.numel(), FORWARD_TILE),)](
        base, coefficients, deltas, output, *sources, base.numel() // WIDTH,
        SOURCES, GROUPS, CHANNELS, FORWARD_TILE, num_warps=NUM_WARPS, enable_fp_fusion=False,
    )
    return output


def _launch_backward(upstream, coefficients, deltas, sources):
    delta_grad = torch.empty_like(deltas)
    source_grads = tuple(torch.empty_like(source) for source in sources)
    rows = upstream.numel() // WIDTH
    _backward[(triton.cdiv(rows * GROUPS, BACKWARD_GROUP_TILE),)](
        upstream.contiguous(), coefficients, deltas, delta_grad, *sources, *source_grads,
        rows, SOURCES, GROUPS, CHANNELS, BACKWARD_GROUP_TILE,
        num_warps=NUM_WARPS, enable_fp_fusion=False,
    )
    # Sum over the broadcast groups after materializing the BF16 group gradients.
    coefficient_grad = delta_grad.sum(dim=-1, dtype=torch.bfloat16)
    return coefficient_grad, delta_grad, *source_grads


class _FusedPostMixer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, base, coefficients, deltas, *sources):
        ctx.save_for_backward(coefficients, deltas, *sources)
        return _launch_forward(base, coefficients, deltas, sources)

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream):
        coefficients, deltas, *sources = ctx.saved_tensors
        return (upstream, *_launch_backward(upstream, coefficients, deltas, sources))


def fused_post_mix(base, coefficients, deltas, sources):
    """Return the fused result for the production geometry, or None for eager dispatch."""
    if (not base.is_cuda or base.size(-1) != WIDTH or not base.numel() or len(sources) != SOURCES
            or coefficients.shape != (*base.shape[:-1], SOURCES)
            or deltas.shape != (*base.shape[:-1], SOURCES, GROUPS)
            or any(source.shape != base.shape for source in sources)):
        return None
    if not all(tensor.device == base.device and tensor.dtype == torch.bfloat16 and tensor.is_contiguous()
               for tensor in (base, coefficients, deltas, *sources)):
        return None
    return _FusedPostMixer.apply(base, coefficients, deltas, *sources)
