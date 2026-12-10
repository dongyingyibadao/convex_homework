"""Causal in-document exact n-gram cache (orders 0, 1, 2, 3, 4, 8, 16) as convex chain links.

For every position t and order k in ORDERS, counts strictly earlier positions j < t in the same
document sharing the same last k tokens, and the share of those followed by target y.
100% causal, zero external index, runs on GPU in <50 ms.
"""
import torch

ORDERS = (0, 1, 2, 3, 4, 8, 16)
EDGES = (1, 2, 3, 5, 9, 17)
BOS = 50256
P = 134217689
B = 1103515245
NBINS = len(EDGES) + 1


def _ranks(key: torch.Tensor) -> torch.Tensor:
    """Number of strictly earlier elements sharing each element's key."""
    ks, order = torch.sort(key, stable=True)
    rank = torch.empty_like(order)
    rank[order] = torch.arange(len(key), device=key.device) - torch.searchsorted(ks, ks)
    return rank


@torch.no_grad()
def doc_components(x: torch.Tensor, y: torch.Tensor, first: torch.Tensor, edges: torch.Tensor):
    """Per order in ORDERS: (q = hit / max(cnt, 1), bin_id or -1, NBINS)."""
    x, y = x.long(), y.long()
    idx = torch.arange(len(x), device=x.device)
    seg = torch.cumsum(((x == BOS) | first).long(), 0)
    off = idx - torch.searchsorted(seg, seg)
    h = torch.zeros_like(x)
    out = []
    for k in range(max(ORDERS) + 1):
        if k in ORDERS:
            ctx = torch.where(off >= k - 1, seg * P + h, -1 - idx)
            cnt = _ranks(ctx)
            hit = _ranks(ctx * 65536 + y)
            out.append((
                hit.float() / cnt.clamp_min(1).float(),
                torch.where(cnt > 0, torch.bucketize(cnt, edges, right=True), -1),
                NBINS,
            ))
        h = (h * B + torch.roll(x, k) + 1) % P
    return out
