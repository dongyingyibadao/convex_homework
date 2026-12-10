"""Expose the stock FA3 varlen interface used by the run-197 candidate."""

from .upstream import flash_attn_varlen_func as _upstream_varlen


def flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, *,
                         softmax_scale=None, causal=False, window_size=(-1, -1)):
    return _upstream_varlen(
        q, k, v, cu_seqlens_q, cu_seqlens_k, None, None, max_seqlen_q, max_seqlen_k,
        softmax_scale=softmax_scale, causal=causal, window_size=window_size,
    )
