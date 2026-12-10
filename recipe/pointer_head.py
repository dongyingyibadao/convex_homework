"""Per-target CE with row-weighted backward for exact mixture responsibilities."""
import torch
import triton
import triton.language as tl
from torch.nn import functional as F

from fused_head import _loss, _row_logsumexp, _softcap, _with_tail_bias, fp8_scale, quantize, mm


GRADIENT_TILE_ROWS = 32
GRADIENT_TILE_COLUMNS = 64
GRADIENT_NUM_WARPS = 4


@triton.jit
def _correct_logits(x, j, positive_count, log_negative_weight):
    return x + tl.where(j >= positive_count, log_negative_weight, 0.)


@triton.jit
def _sampled_loss(logits, targets, lse, losses, stride, vocab,
                  positive_count, log_negative_weight, block: tl.constexpr, softcap: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    row_offset = row * stride
    j = tl.arange(0, block)
    x = tl.load(logits + row_offset + j, j < vocab, -float("inf")).to(tl.float32)
    target = tl.load(logits + row_offset + tl.load(targets + row)).to(tl.float32)
    if softcap:
        x = tl.where(j < vocab, _softcap(x), -float("inf"))
        target = _softcap(target)
    z = _row_logsumexp(_correct_logits(x, j, positive_count, log_negative_weight))
    tl.store(lse + row, z)
    tl.store(losses + row, z - target)


@triton.jit
def _gradient_values(x, targets, lse, weights, scale, j, vocab, fp8: tl.constexpr,
                     sampled: tl.constexpr, positive_count, log_negative_weight, softcap: tl.constexpr,
                     bias=None, bias_cols: tl.constexpr=0):
    if softcap:
        sigmoid = tl.sigmoid((x + 5.0) / 7.5)
        derivative = (23.0 / 7.5) * sigmoid * (1.0 - sigmoid)
        x = tl.where(j < vocab, 23.0 * sigmoid, -float("inf"))
    if sampled:
        x = _correct_logits(x, j, positive_count, log_negative_weight)
    x = _with_tail_bias(x, j, vocab, bias, bias_cols)
    d = tl.exp(x - lse) - (j == targets).to(tl.float32)
    if softcap:
        d *= derivative
    d *= weights
    if fp8:
        d /= tl.load(scale)
    return d


@triton.jit
def _row_gradient(logits, targets, lse, output, weights, scale, stride,
                  vocab, fp8: tl.constexpr, block: tl.constexpr, sampled: tl.constexpr,
                  positive_count, log_negative_weight, softcap: tl.constexpr, bias=None, bias_cols: tl.constexpr=0):
    row = tl.program_id(0).to(tl.int64)
    row_offset = row * stride
    j = tl.program_id(1)*block+tl.arange(0,block)
    x = tl.load(logits+row_offset+j,j<vocab,-float("inf")).to(tl.float32)
    d = _gradient_values(x, tl.load(targets + row), tl.load(lse + row), tl.load(weights + row), scale,
                         j, vocab, fp8, sampled, positive_count, log_negative_weight, softcap, bias, bias_cols)
    tl.store(output+row_offset+j,d,j<stride)


@triton.jit
def _gradient_rows(logits, targets, lse, output, weights, scale, stride: tl.constexpr,
                   vocab: tl.constexpr, fp8: tl.constexpr, block: tl.constexpr, softcap: tl.constexpr,
                   bias=None, bias_cols: tl.constexpr=0):
    _row_gradient(logits, targets, lse, output, weights, scale, stride, vocab, fp8, block,
                  False, 0, 0., softcap, bias, bias_cols)


@triton.jit
def _gradient_sampled(logits, targets, lse, output, weights, scale, stride,
                      vocab, fp8: tl.constexpr, block: tl.constexpr, positive_count, log_negative_weight,
                      softcap: tl.constexpr):
    _row_gradient(logits, targets, lse, output, weights, scale, stride, vocab, fp8, block,
                  True, positive_count, log_negative_weight, softcap)


@triton.jit
def _gradient_both_layouts(logits, targets, lse, output, transposed, weights, scale, rows, stride,
                           vocab, positive_count, log_negative_weight, sampled: tl.constexpr,
                           softcap: tl.constexpr, tile_rows: tl.constexpr, tile_columns: tl.constexpr):
    row_base = tl.program_id(1) * tile_rows
    column_base = tl.program_id(0) * tile_columns
    tile_size: tl.constexpr = tile_rows * tile_columns
    tile_shape: tl.constexpr = (tile_rows, tile_columns)
    index = tl.arange(0, tile_size)
    row = row_base + index // tile_columns
    column = column_base + index % tile_columns
    row_offsets = row.to(tl.int64) * stride + column
    logits_mask = (row < rows) & (column < vocab)
    x = tl.load(logits + row_offsets, logits_mask, -float("inf")).to(tl.float32)

    row_ids = row_base + tl.arange(0, tile_rows)
    target = tl.load(targets + row_ids, row_ids < rows, -1)
    row_lse = tl.load(lse + row_ids, row_ids < rows, 0.)
    weight = tl.load(weights + row_ids, row_ids < rows, 0.)
    target = tl.broadcast_to(target[:, None], tile_shape).reshape((tile_size,))
    row_lse = tl.broadcast_to(row_lse[:, None], tile_shape).reshape((tile_size,))
    weight = tl.broadcast_to(weight[:, None], tile_shape).reshape((tile_size,))
    d = _gradient_values(x, target, row_lse, weight, scale, column, vocab, True,
                         sampled, positive_count, log_negative_weight, softcap).to(tl.float8e5)

    # The flat row-major store anchors the gradient arithmetic to one layout.
    # On Triton 3.2 the reshape before the second store moves only FP8 values.
    tl.store(output + row_offsets, d, (row < rows) & (column < stride))
    column_ids = column_base + tl.arange(0, tile_columns)
    column_offsets = column_ids[:, None].to(tl.int64) * rows + row_ids[None, :]
    transpose_mask = (column_ids[:, None] < stride) & (row_ids[None, :] < rows)
    tl.store(transposed + column_offsets, tl.trans(d.reshape(tile_shape)), transpose_mask)


def _output_gradients(logits, targets, lse, weights, scale, vocab, fp8, correction, softcap, dual_layout, bias):
    rows, stride = logits.shape
    dtype = torch.float8_e5m2 if fp8 else torch.bfloat16
    dy = torch.empty_like(logits, dtype=dtype)
    if fp8 and dual_layout:
        dy_t = torch.empty((stride, rows), device=logits.device, dtype=dtype)
        grid = (triton.cdiv(stride, GRADIENT_TILE_COLUMNS), triton.cdiv(rows, GRADIENT_TILE_ROWS))
        _gradient_both_layouts[grid](
            logits, targets, lse, dy, dy_t, weights, scale, rows, stride, vocab,
            *(correction if correction is not None else (0, 0.)), correction is not None,
            softcap, GRADIENT_TILE_ROWS, GRADIENT_TILE_COLUMNS, num_warps=GRADIENT_NUM_WARPS,
        )
        return dy, dy_t

    grid = (rows, triton.cdiv(stride, 1024))
    if correction is None:
        _gradient_rows[grid](logits, targets, lse, dy, weights, scale, stride,
                             vocab, fp8, 1024, softcap, bias, 0 if bias is None else bias.numel(), num_warps=4)
    else:
        _gradient_sampled[grid](logits, targets, lse, dy, weights, scale, stride,
                                vocab, fp8, 1024, *correction, softcap, num_warps=4)
    return dy, None


class PerTargetHead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, targets, fp8, correction, weight_scale, softcap, dual_layout, bias):
        rows = x.size(0)
        vocab = w.size(0)
        # Bucket sampled projections to bound the number of GEMM shapes.
        alignment = 256 if correction is not None else 16
        stride = triton.cdiv(vocab, alignment) * alignment
        if fp8:
            a, sa = quantize(x.contiguous(), rows)
            b, sb = quantize(w.contiguous(), stride, scale=weight_scale,
                             variable_rows=correction is not None)
            logits = mm(a,b.T,sa,sb)
        else:
            a,b = x.bfloat16().contiguous(),F.pad(w.bfloat16(), (0, 0, 0, stride-vocab))
            logits = a @ b.T
            sa = sb = x.new_empty(0)
        targets = targets.contiguous()
        lse = torch.empty(rows, device=x.device, dtype=torch.float32)
        losses = torch.empty_like(lse)
        block = triton.next_power_of_2(vocab)
        if correction is None:
            _loss[(rows,)](logits, targets, lse, losses, stride, vocab, block, softcap=softcap,
                           bias=bias, bias_cols=0 if bias is None else bias.numel(), num_warps=16)
        else:
            _sampled_loss[(rows,)](logits, targets, lse, losses, stride, vocab, *correction,
                                    block, softcap, num_warps=8 if block <= 16384 else 16)
        ctx.save_for_backward(a,b,sa,sb,logits,targets,lse,bias)
        ctx.fp8, ctx.vocab, ctx.xtype, ctx.wtype = fp8,vocab,x.dtype,w.dtype
        ctx.correction = correction
        ctx.softcap = softcap
        ctx.dual_layout = dual_layout
        return losses

    @staticmethod
    def backward(ctx,weights):
        a,b,sa,sb,logits,targets,lse,bias=ctx.saved_tensors
        weights=weights.contiguous()
        scale=weights.abs().amax().clamp_min(1e-20)/32768 if ctx.fp8 else weights.new_ones(())
        dy, dy_t = _output_gradients(logits, targets, lse, weights, scale, ctx.vocab, ctx.fp8,
                                     ctx.correction, ctx.softcap, ctx.dual_layout, bias)
        if ctx.fp8:
            dx=mm(dy,b.T.contiguous().T,scale,sb)
            if dy_t is None:
                dy_t = dy.T.contiguous()
            dw=mm(dy_t,a.T.contiguous().T,scale,sa)
        else:
            dx=dy@b
            dw=dy.T@a
        return dx.to(ctx.xtype),dw[:ctx.vocab].to(ctx.wtype),None,None,None,None,None,None,None


def per_target(hidden, weight, targets, fp8, sampled_vocabulary=None, *, softcap=False, dual_layout=False, tail_bias=None):
    with torch.autocast("cuda",enabled=False):
        correction = weight_scale = None
        if sampled_vocabulary is not None:
            if fp8:
                # Match the control's FP8 rounding for retained weight rows.
                with torch.no_grad():
                    weight_scale = fp8_scale(weight)
            weight = weight.index_select(0, sampled_vocabulary.ids)
            targets = sampled_vocabulary.local_targets
            correction = (sampled_vocabulary.positive_count, sampled_vocabulary.log_negative_weight)
        return PerTargetHead.apply(hidden.reshape(-1, hidden.size(-1)), weight, targets.reshape(-1),
                                   fp8, correction, weight_scale, softcap, dual_layout, tail_bias)
