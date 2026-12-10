"""Hopper tied-vocabulary output projection and full-vocabulary mean cross entropy."""
import torch
import triton
import triton.language as tl
from torch.nn import functional as F


@triton.jit
def _quantize_block(src, out, scale, size, padded, block: tl.constexpr):
    i = tl.program_id(0).to(tl.int64)*block + tl.arange(0,block)
    values = tl.load(src+i, i<size, 0).to(tl.float32) / tl.load(scale)
    tl.store(out+i, tl.maximum(-448.,tl.minimum(values,448.)), i<padded)


@triton.jit
def _quantize(src, out, scale, size: tl.constexpr, padded: tl.constexpr, block: tl.constexpr):
    _quantize_block(src, out, scale, size, padded, block)


@triton.jit
def _quantize_variable_rows(src, out, scale, size, padded, block: tl.constexpr):
    _quantize_block(src, out, scale, size, padded, block)


@triton.jit
def _row_logsumexp(x):
    max_x = tl.max(x, 0)
    return max_x + tl.log(tl.sum(tl.exp(x - max_x), 0))


@triton.jit
def _softcap(x):
    return 23.0 * tl.sigmoid((x + 5.0) / 7.5)


@triton.jit
def _with_tail_bias(x, columns, vocab, bias, bias_cols: tl.constexpr):
    if bias_cols:
        index = columns - (vocab - bias_cols)
        x = x + tl.load(bias + index, (index >= 0) & (index < bias_cols), other=0.).to(tl.float32)
    return x


@triton.jit
def _loss(logits, targets, lse, losses, stride: tl.constexpr, vocab: tl.constexpr, block: tl.constexpr,
          save_lse: tl.constexpr=True, softcap: tl.constexpr=False, bias=None, bias_cols: tl.constexpr=0):
    row = tl.program_id(0).to(tl.int64)
    row_offset = row * stride
    j = tl.arange(0,block)
    x = tl.load(logits+row_offset+j, j<vocab, -float("inf")).to(tl.float32)
    target_col = tl.load(targets+row)
    target = tl.load(logits+row_offset+target_col).to(tl.float32)
    if softcap:
        x = tl.where(j < vocab, _softcap(x), -float("inf"))
        target = _softcap(target)
    x = _with_tail_bias(x, j, vocab, bias, bias_cols)
    target = _with_tail_bias(target, target_col, vocab, bias, bias_cols)
    z = _row_logsumexp(x)
    if save_lse:
        tl.store(lse+row,z)
    tl.store(losses+row,z-target)


@triton.jit
def _gradient(logits, targets, lse, output, multiplier, stride: tl.constexpr, vocab: tl.constexpr,
              fp8: tl.constexpr, rows: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    row_offset = row * stride
    j = tl.program_id(1)*block + tl.arange(0,block)
    x = tl.load(logits+row_offset+j, j<vocab, -float("inf")).to(tl.float32)
    dy = tl.exp(x-tl.load(lse+row)) - (j==tl.load(targets+row)).to(tl.float32)
    if fp8:
        # Fixed exact scale covers the entire probability-minus-target range.
        dy *= 32768.
    else:
        dy *= tl.load(multiplier)/rows
    tl.store(output+row_offset+j,dy,j<stride)


def fp8_scale(x):
    lo, hi = torch.aminmax(x)
    return torch.maximum(-lo, hi).float().clamp_min_(1e-12) / 448


def quantize(x,padded_rows,*,scale=None,variable_rows=False):
    if scale is None:
        scale = fp8_scale(x)
    out = torch.empty((padded_rows,x.size(1)),dtype=torch.float8_e4m3fn,device=x.device)
    kernel = _quantize_variable_rows if variable_rows else _quantize
    kernel[(triton.cdiv(out.numel(),1024),)](x,out,scale,x.numel(),out.numel(),1024)
    return out,scale


def mm(a,b,sa,sb):
    return torch._scaled_mm(a,b,scale_a=sa,scale_b=sb,out_dtype=torch.bfloat16,use_fast_accum=False)


class TiedHead(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,targets,fp8):
        rows,width = x.shape
        vocab = w.size(0)
        if rows%16 or width%16:
            raise ValueError("Hopper head requires training rows and hidden width divisible by 16")
        x = x.contiguous()
        w = w.contiguous()
        if fp8:
            stride = triton.cdiv(vocab,16)*16
            a,sa = quantize(x,rows)
            b,sb = quantize(w,stride)
            logits = mm(a,b.T,sa,sb)
        else:
            a,b = x.bfloat16(),w.bfloat16()
            logits = a @ b.T
            stride = vocab
            sa = sb = x.new_empty(0)
        targets = targets.contiguous()
        lse = torch.empty(rows,device=x.device,dtype=torch.float32)
        losses = torch.empty_like(lse)
        _loss[(rows,)](logits,targets,lse,losses,stride,vocab,triton.next_power_of_2(vocab),num_warps=16)
        ctx.save_for_backward(a,b,sa,sb,logits,targets,lse)
        ctx.fp8,ctx.vocab,ctx.xtype,ctx.wtype = fp8,vocab,x.dtype,w.dtype
        return losses.mean()

    @staticmethod
    def backward(ctx,grad_out):
        a,b,sa,sb,logits,targets,lse = ctx.saved_tensors
        rows,stride = logits.shape
        dtype = torch.float8_e5m2 if ctx.fp8 else torch.bfloat16
        dy = torch.empty((rows,stride),device=a.device,dtype=dtype)
        _gradient[(rows,triton.cdiv(stride,1024))](logits,targets,lse,dy,grad_out,stride,ctx.vocab,
                                                  ctx.fp8,rows,1024,num_warps=4)
        if ctx.fp8:
            sg = grad_out.float()/(32768*rows)
            # cuBLASLt scaled GEMM requires row-major lhs and column-major rhs.
            dx = mm(dy,b.T.contiguous().T,sg,sb)
            dw = mm(dy.T.contiguous(),a.T.contiguous().T,sg,sa)[:ctx.vocab]
        else:
            dx = dy @ b
            dw = dy.T @ a
        return dx.to(ctx.xtype),dw.to(ctx.wtype),None,None


def head_loss(hidden,weight,targets,*,fp8):
    # The GEMM dtypes are explicit; avoid an outer autocast on torch.mm.
    with torch.autocast("cuda",enabled=False):
        return TiedHead.apply(hidden.reshape(-1,hidden.size(-1)),weight,targets.reshape(-1),fp8)


@torch.no_grad()
def aligned_eval_weight(weight):
    """Prepare the run-148 BF16 projection layout once per validation pass."""
    padding = (-weight.size(0)) % 16
    return F.pad(weight.bfloat16(), (0, 0, 0, padding))


@torch.no_grad()
def eval_token_losses(hidden, weight, targets, *, projection_weight=None, softcap=False):
    """Return one FP32 cross-entropy for each real target, including short tail windows."""
    # Match the ordinary model's BF16-autocast F.linear, including weight caching.
    projection_weight = weight if projection_weight is None else projection_weight
    with torch.autocast(hidden.device.type, dtype=torch.bfloat16):
        logits = F.linear(hidden, projection_weight)
    vocab = weight.size(0)
    rows = targets.numel()
    logits = logits.reshape(rows, projection_weight.size(0))
    losses = torch.empty(rows, device=logits.device, dtype=torch.float32)
    # The loss uses the physical row stride and masks columns outside the real vocabulary.
    _loss[(rows,)](logits, targets.reshape(-1).contiguous(), losses, losses, logits.stride(0),
                   vocab, triton.next_power_of_2(vocab), save_lse=False, softcap=softcap, num_warps=16)
    return losses


@torch.no_grad()
def eval_head_loss(hidden, weight, targets, *, projection_weight=None, softcap=False):
    return eval_token_losses(hidden, weight, targets, projection_weight=projection_weight, softcap=softcap).double().mean()
