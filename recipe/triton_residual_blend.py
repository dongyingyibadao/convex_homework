"""Blend two BF16 residual branches using the eager rounding boundaries."""

import torch
import triton
import triton.language as tl


TILE = 1024
NUM_WARPS = 4


@triton.jit(do_not_specialize_on_alignment=["BaseGain", "UpdateGain"])
def _forward(Base, Update, BaseGain, UpdateGain, Out, elements, tile: tl.constexpr):
    index = tl.program_id(0) * tile + tl.arange(0, tile)
    valid = index < elements
    base = tl.load(Base + index, valid, 0).to(tl.float32)
    update = tl.load(Update + index, valid, 0).to(tl.float32)
    base_gain = tl.load(BaseGain).to(tl.float32)
    update_gain = tl.load(UpdateGain).to(tl.float32)
    left = (base_gain * base).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
    right = (update_gain * update).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
    tl.store(Out + index, left + right, valid)


@triton.jit(do_not_specialize_on_alignment=["BaseGain", "UpdateGain"])
def _backward(Base, Update, BaseGain, UpdateGain, Upstream, Dbase, Dupdate,
              DbaseGainProducts, DupdateGainProducts, elements, tile: tl.constexpr):
    index = tl.program_id(0) * tile + tl.arange(0, tile)
    valid = index < elements
    upstream = tl.load(Upstream + index, valid, 0).to(tl.float32)
    base = tl.load(Base + index, valid, 0).to(tl.float32)
    update = tl.load(Update + index, valid, 0).to(tl.float32)
    base_gain = tl.load(BaseGain).to(tl.float32)
    update_gain = tl.load(UpdateGain).to(tl.float32)
    tl.store(Dbase + index, upstream * base_gain, valid)
    tl.store(Dupdate + index, upstream * update_gain, valid)
    tl.store(DbaseGainProducts + index, upstream * base, valid)
    tl.store(DupdateGainProducts + index, upstream * update, valid)


class _ResidualBlend(torch.autograd.Function):
    @staticmethod
    def forward(ctx, base, update, base_gain, update_gain):
        ctx.save_for_backward(base, update, base_gain, update_gain)
        output = torch.empty_like(base)
        _forward[(triton.cdiv(base.numel(), TILE),)](
            base, update, base_gain, update_gain, output, base.numel(), TILE,
            num_warps=NUM_WARPS, enable_fp_fusion=False,
        )
        return output

    @staticmethod
    def backward(ctx, upstream):
        base, update, base_gain, update_gain = ctx.saved_tensors
        # Preserve the eager reduction layout for strided gradients and the
        # differentiable ATen operations when constructing a higher-order graph.
        if not upstream.is_contiguous() or torch.is_grad_enabled():
            return (
                upstream * base_gain, upstream * update_gain,
                (upstream * base).sum(), (upstream * update).sum(),
            )
        dbase = torch.empty_like(base)
        dupdate = torch.empty_like(update)
        base_gain_products = torch.empty_like(base)
        update_gain_products = torch.empty_like(update)
        _backward[(triton.cdiv(base.numel(), TILE),)](
            base, update, base_gain, update_gain, upstream, dbase, dupdate,
            base_gain_products, update_gain_products, base.numel(), TILE,
            num_warps=NUM_WARPS, enable_fp_fusion=False,
        )
        # Eager MulBackward rounds each product to BF16 and sum_to(()) uses
        # ATen sum. Keep the product dtype, layout, and reduction identical.
        return dbase, dupdate, base_gain_products.sum(), update_gain_products.sum()


def residual_blend(base, update, base_gain, update_gain):
    if (
        base.is_cuda and base.numel() and base.shape == update.shape
        and base_gain.ndim == update_gain.ndim == 0
        and all(
            tensor.device == base.device and tensor.dtype == torch.bfloat16 and tensor.is_contiguous()
            for tensor in (base, update, base_gain, update_gain)
        )
    ):
        return _ResidualBlend.apply(base, update, base_gain, update_gain)
    return base_gain * base + update_gain * update
