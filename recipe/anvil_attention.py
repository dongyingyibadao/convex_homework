"""ANVIL2 paired and mixed-width attention with packed CUDA backends."""

from functools import lru_cache
import math

import torch
from torch import nn
from torch.nn import functional as F


@lru_cache(maxsize=32)
def rotary_factors(length, rotary_width, window_history, base_scale, device, dtype):
    # The frequency update follows Yarn.apply at the pinned upstream commit.
    with torch.inference_mode(False):
        freq = (1 / 1024) ** torch.linspace(0, 1, rotary_width // 2, device=device)
        scale = base_scale
        for old, new in zip(window_history, window_history[1:]):
            fraction = (old * freq / (2 * math.pi) - 1).div(31).clamp(0, 1)
            freq = freq * (old / new + fraction * (1 - old / new))
            scale *= 1 + 0.2 * math.log(new / old)
        angles = torch.arange(length, device=device)[:, None] * freq
        return angles.cos().to(dtype), angles.sin().to(dtype), scale


def normalized_rotary(x, cosine, sine):
    width = 2 * cosine.size(-1)
    normed = F.rms_norm(x.float(), (x.size(-1),), eps=1.1920928955078125e-7)
    first, second = normed[..., :width].unflatten(-1, (-1, 2)).unbind(-1)
    cosine, sine = cosine.float(), sine.float()
    rotated = torch.stack((first * cosine + second * sine, second * cosine - first * sine), -1).flatten(-2)
    return torch.cat((rotated, normed[..., width:]), -1).to(x.dtype)


def document_offsets(starts, *, backend="aten"):
    if not starts.is_cuda or (backend == "aten" and not torch.backends.cuda.is_flash_attention_available()):
        return None
    offsets = starts.flatten().nonzero().flatten().to(dtype=torch.int32)
    return F.pad(offsets, (0, 1), value=starts.numel())


@lru_cache(maxsize=1)
def load_flash_attention3():
    try:
        from flash_attn3 import flash_attn_varlen_func
    except (ImportError, OSError) as error:
        raise RuntimeError("The fa3 backend requires the pinned flash_attn3 package on PYTHONPATH") from error
    return flash_attn_varlen_func


class PackedFlashAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, offsets, length, window, scale):
        result, lse, seed, offset, _ = torch.ops.aten._flash_attention_forward(
            query, key, value, offsets, offsets, length, length, 0.0, True, False,
            scale=scale, window_size_left=window, window_size_right=0,
        )
        ctx.save_for_backward(query, key, value, result, lse, offsets, seed, offset)
        ctx.length, ctx.window, ctx.scale = length, window, scale
        return result

    @staticmethod
    def backward(ctx, gradient):
        query, key, value, result, lse, offsets, seed, offset = ctx.saved_tensors
        gradients = torch.ops.aten._flash_attention_backward(
            gradient, query, key, value, result, lse, offsets, offsets, ctx.length, ctx.length,
            0.0, True, seed, offset, scale=ctx.scale, window_size_left=ctx.window, window_size_right=0,
        )
        return (*gradients, None, None, None, None)


def window_attention(query, key, value, starts, offsets, window, scale, paired, max_attention_length=None,
                     *, backend="aten"):
    batch, length, heads, value_width = value.shape
    max_length = length if max_attention_length is None else max_attention_length
    if paired:
        # Pair each head with the corresponding head in the other half of the head bank.
        length, heads = length * 2, heads // 2
        max_length *= 2
        query = query.reshape(batch, length, heads, -1)
        key = key.reshape_as(query)
        value = value.reshape(batch, length, heads, value_width)
        offsets = None if offsets is None else offsets * 2
    # Use the same padded geometry for both packed CUDA backends.
    padding = value_width - query.size(-1)
    if padding:
        query, key = F.pad(query, (0, padding)), F.pad(key, (0, padding))
    if (offsets is not None and query.is_cuda and query.dtype in (torch.bfloat16, torch.float16)
            and (backend == "fa3" or torch.backends.cuda.is_flash_attention_available())):
        q, k, v = query.flatten(0, 1), key.flatten(0, 1), value.flatten(0, 1)
        if backend == "fa3":
            result, _ = load_flash_attention3()(
                q, k, v, offsets, offsets, max_length, max_length,
                softmax_scale=scale, causal=True, window_size=(window, 0),
            )
        else:
            result = PackedFlashAttention.apply(q, k, v, offsets, max_length, window, scale)
        result = result.view_as(value)
    else:
        if offsets is not None:
            attention_starts = starts.new_zeros(batch * length)
            attention_starts[offsets[:-1].long()] = True
            segment = attention_starts.view(batch, length).cumsum(dim=-1)
        else:
            segment = starts.cumsum(dim=-1)
            if paired:
                segment = segment.repeat_interleave(2, dim=-1)
        positions = torch.arange(length, device=query.device)
        distance = positions[:, None] - positions[None, :]
        mask = (distance >= 0) & (distance <= window)
        mask = mask & (segment[:, :, None] == segment[:, None, :])
        result = F.scaled_dot_product_attention(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2),
            attn_mask=mask[:, None], scale=scale,
        ).transpose(1, 2)
    return result.reshape(batch, starts.size(-1), -1, value_width)


class Attention(nn.Module):
    def __init__(self, config, index, linear):
        super().__init__()
        self.heads = config.n_head
        self.head_width = config.n_embd // config.n_head
        self.rotary_width = config.rotary_width
        self.triton_qk_rotary = config.triton_qk_rotary
        self.backend = config.attention_backend
        self.wide = index in (3, 10)
        self.paired = index in (0, 2, 5)
        self.key_width = self.head_width if self.wide else self.rotary_width
        self.value_width = self.rotary_width if index in (1, 8) else self.head_width
        self.projection_widths = (self.heads * self.key_width,) * 2 + (self.heads * self.value_width,)
        self.qkv = linear(config.n_embd, sum(self.projection_widths), bias=False)
        self.out = linear(self.heads * self.value_width, config.n_embd, bias=False)
        self.input_gain = nn.Parameter(torch.tensor(0.5))
        self.output_gain = nn.Parameter(torch.tensor(1.0))

    def forward(self, x, starts, offsets, window_history, values=None, gate=None, exclusion=None, *,
                window=None, max_attention_length=None):
        heads, qk_width, v_width = self.heads, self.key_width, self.value_width
        q, k, v = self.qkv(x * self.input_gain.to(x.dtype)).split(self.projection_widths, dim=-1)
        q, k = q.unflatten(-1, (heads, qk_width)), k.unflatten(-1, (heads, qk_width))
        v = v.unflatten(-1, (heads, v_width))
        if values is not None:
            v = v + values[..., :v_width].to(v.dtype)

        length = starts.size(-1)
        cosine, sine, scale = rotary_factors(
            2 * length if self.paired else length, self.rotary_width, window_history,
            0.085 if self.wide else 0.13, x.device, q.dtype,
        )
        if self.paired:
            parity = torch.arange(heads, device=x.device) % 2
            phases = 2 * torch.arange(length, device=x.device)[:, None] + parity
            cosine, sine = cosine[phases][None], sine[phases][None]
        else:
            cosine, sine = cosine[None, :, None], sine[None, :, None]
        if self.triton_qk_rotary and q.is_cuda and q.dtype == torch.bfloat16:
            from triton_rotary import rotary
            fast_q = rotary(q, cosine, sine, v_width)
            fast_k = rotary(k, cosine, sine, v_width)
        else:
            fast_q = fast_k = None
        if fast_q is None or fast_k is None:
            q, k = normalized_rotary(q, cosine, sine), normalized_rotary(k, cosine, sine)
        else:
            q, k = fast_q, fast_k
        if self.wide and qk_width > self.rotary_width:
            rest = k[..., self.rotary_width:]
            previous = F.pad(rest[:, :-1], (0, 0, 0, 0, 1, 0))
            # Reset the shifted key lanes at every document and fixed row start.
            k = torch.cat((k[..., :self.rotary_width], torch.where(starts[:, :, None, None], rest, previous)), -1)

        attention_window = window_history[-1] if window is None else window
        backend = self.backend if self.training else "aten"
        result = window_attention(q, k, v, starts, offsets, attention_window, scale, self.paired,
                                  max_attention_length, backend=backend)
        if exclusion is not None:
            projection = (result.float() * v.float()).sum(-1, keepdim=True)
            value_norm = v.float().square().sum(-1, keepdim=True).clamp_min(1e-8)
            result = result - (exclusion.tanh().unsqueeze(-1) * projection / value_norm).to(v.dtype) * v
        if gate is not None:
            result = result * gate.unsqueeze(-1).to(result.dtype)
        return self.out(result.flatten(-2)) * self.output_gain.to(result.dtype)
