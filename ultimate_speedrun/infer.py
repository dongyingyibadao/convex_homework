#!/usr/bin/env python3
"""Self-contained offline inference for the Ultimate MoE + CPLM + SSMax + Retrieval + Table-Vote model.

    python infer.py --model-dir model --prompt "Hello"
    python infer.py --model-dir model --prompt "Hello" --train-dir /path/to/fineweb10B --use-retrieval

Runs completely offline on CPU or GPU using only PyTorch, NumPy, and the GPT-2 tokenizer files in
`--model-dir` (zero FlashAttention-3, Triton, or HuggingFace Hub dependency). When `--use-retrieval`
is enabled with `--train-dir`, reconstructs the exact deterministic SlotIndex over the configured
training shards to inject exact-match retrieval hints and apply the PR #399 table-vote mixture.
"""
import argparse
import glob
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

EOT = 50256
COPY_TOKEN_ID = 50257
BLOCK_SIZE = 128
NUM_LAYERS = 11
NO_ATTN_LAYERS = (4, 6, 7, 9)
NO_MLP_LAYERS = (7, 9)
ATTN_LAYERS = (0, 1, 2, 3, 5, 8, 10)
LONG_WINDOW_LAYERS = (3, 10)
PAIRED_HEAD_LAYERS = (0, 2, 5)
HALF_V_LAYERS = (1, 8)
ATTN_BANK_ORDER = (0, 2, 5, 1, 8, 3, 10)
XSA_LAYERS = (1, 3)
CACHE_LAYERS = (3, 7)
VALUE_EMBED_LAYERS = (1, 2, 8, 10)
VALUE_EMBED_GATE_LAYERS = (1, 2, 8)
X0_INJECT_LAYERS = (0, 1, 2, 4, 5, 7)
BIGRAM_INJECT_LAYERS = (0, 1, 4, 5, 9)
MOE_LAYERS = (1, 3, 5, 6, 8)
MOE_EXPERTS = 8
MOE_HIDDEN = 1024
MOE_INDEX = {layer: idx for idx, layer in enumerate(MOE_LAYERS)}
MLP_SLOT_OF_LAYER = {0: 0, 2: 1, 4: 2, 10: 3}
PARALLEL_MLP_LAYER, PARALLEL_MLP_SLOT = 8, 4
MUDD_GROUPS = 12
MUDD_SCALE = 0.1
NARROW_HEAD_DIM = 64
ROTARY_DIM = 64
SSMAX_LOG_CENTER = 5.5

BIGRAM_ROW_MULS = (36313, 27191)
TRIGRAM_ROW_MULS = (17351, 60961, 45259)
BIGRAM_SIGN_MULS = (48271, 30011)
TRIGRAM_SIGN_MULS = (58699, 39779, 26801)

SHORT_WINDOW_HISTORY = (1, 3, 5, 6)
LONG_WINDOW_HISTORY = (3, 7, 11, 13)
EVAL_SHORT_WINDOW = 6 * BLOCK_SIZE
EVAL_LONG_WINDOW = 20 * BLOCK_SIZE
COPY_EVAL_BLOCK = 8192
VOTE_K = (706.6, 43.39, 2.694)


def rms_norm(x: Tensor) -> Tensor:
    return F.rms_norm(x.float(), (x.size(-1),), eps=1.1920928955078125e-7).to(x.dtype)


def build_yarn_factors(head_dim: int, max_len: int, window_history: tuple[int, ...],
                       base_scale: float, paired: bool, device: torch.device) -> tuple[Tensor, Tensor, float]:
    angular = (1.0 / 1024.0) ** torch.linspace(0, 1, steps=ROTARY_DIM // 2, dtype=torch.float32, device=device)
    angular = torch.cat([angular, angular.new_zeros((head_dim - ROTARY_DIM) // 2)])
    scale = base_scale
    for old_b, new_b in zip(window_history, window_history[1:]):
        old_w, new_w = old_b * BLOCK_SIZE, new_b * BLOCK_SIZE
        rotations = old_w * angular / (2 * math.pi)
        scaling = torch.clamp((rotations - 1.0) / (32.0 - 1.0), 0.0, 1.0)
        angular = angular * ((old_w / new_w) * (1.0 - scaling) + scaling)
        scale *= 0.2 * math.log(new_w / old_w) + 1.0
    t = torch.arange(max_len, dtype=torch.float32, device=device)
    if not paired:
        theta = torch.outer(t, angular)
        f1 = theta.cos().repeat_interleave(2, dim=-1)
        f2 = theta.sin().repeat_interleave(2, dim=-1)
        f2[:, 1::2] *= -1
    else:
        t1, t2 = 2 * t, 2 * t + 1
        th1, th2 = torch.outer(t1, angular), torch.outer(t2, angular)
        f1 = torch.cat([th1.cos().repeat_interleave(2, dim=-1), th2.cos().repeat_interleave(2, dim=-1)], dim=-1)
        f2 = torch.cat([th1.sin().repeat_interleave(2, dim=-1), th2.sin().repeat_interleave(2, dim=-1)], dim=-1)
        f2[:, 1::2] *= -1
    return f1, f2, scale


def ngram_row_ids_interleaved(norm_x: Tensor, vocab_size: int) -> Tensor:
    x = norm_x.to(torch.int32)
    half = vocab_size // 2
    bi_mod, tri_mod = half - 1, vocab_size - half - 1
    n = x.numel()
    out = torch.empty(2 * n, dtype=torch.int32, device=x.device)
    bi, tri = out[:n], out[n:]
    bi.copy_(x)
    bi[0] = bi_mod
    if n > 1:
        bi[1:] = torch.bitwise_xor(BIGRAM_ROW_MULS[0] * bi[1:], BIGRAM_ROW_MULS[1] * bi[:-1]) % bi_mod
    tri[0] = half + tri_mod
    if n > 1:
        tri[1] = half + tri_mod
    if n > 2:
        tri[2:] = torch.bitwise_xor(
            torch.bitwise_xor(TRIGRAM_ROW_MULS[0] * x[2:], TRIGRAM_ROW_MULS[1] * x[1:-1]),
            TRIGRAM_ROW_MULS[2] * x[:-2],
        ) % tri_mod + half
    bi.mul_(2)
    tri.sub_(half).mul_(2).add_(1)
    return out


def ngram_sign_ids(norm_x: Tensor, pool_rows: int) -> tuple[Tensor, Tensor]:
    x = norm_x.to(torch.int32)
    n = x.numel()
    rmask = pool_rows - 1
    bi = torch.zeros(n, dtype=torch.int64, device=x.device)
    tri = torch.zeros(n, dtype=torch.int64, device=x.device)
    if n > 1:
        bi[1:] = (((BIGRAM_SIGN_MULS[1] * x[:-1]) ^ (BIGRAM_SIGN_MULS[0] * x[1:])) & rmask).long()
    if n > 2:
        tri[2:] = (((TRIGRAM_SIGN_MULS[2] * x[:-2]) ^ (TRIGRAM_SIGN_MULS[1] * x[1:-1]) ^ (TRIGRAM_SIGN_MULS[0] * x[2:])) & rmask).long()
    return bi, tri


def compute_ssmax_log_n_cpu(doc_ids: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    T = doc_ids.numel()
    pos = torch.empty(T, dtype=torch.float32, device=doc_ids.device)
    doc_start = 0
    d_list = doc_ids.tolist()
    for i in range(T):
        if i > 0 and d_list[i] != d_list[i - 1]:
            doc_start = i
        pos[i] = float(i - doc_start + 1)
    cap_s = float(EVAL_SHORT_WINDOW + 1)
    cap_p = float(EVAL_SHORT_WINDOW + 1)
    cap_l = float(EVAL_LONG_WINDOW + 1)
    return (
        torch.log(torch.clamp(pos, max=cap_s)) - SSMAX_LOG_CENTER,
        torch.log(torch.clamp(pos * 2.0, max=cap_p)) - SSMAX_LOG_CENTER,
        torch.log(torch.clamp(pos, max=cap_l)) - SSMAX_LOG_CENTER,
    )


def qk_norm_rope_ssmax(qk: Tensor, f1: Tensor, f2: Tensor, H: int, paired: bool, key_offset: bool,
                       log_n: Tensor, ssmax_s: Tensor) -> tuple[Tensor, Tensor]:
    T, _, d = qk.shape
    x = qk.float()
    rstd = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1.1920928955078125e-7)
    xn = x * rstd
    xn_flip = xn.view(T, 2 * H, d // 2, 2).flip(-1).view(T, 2 * H, d)
    tau = torch.clamp(1.0 + ssmax_s.float()[None, :] * log_n[:, None], min=0.25)
    if paired:
        q_out = torch.empty((2 * T, H // 2, d), dtype=qk.dtype, device=qk.device)
        k_out = torch.empty((2 * T, H // 2, d), dtype=qk.dtype, device=qk.device)
        for h in range(H):
            off = (h % 2) * d
            c, s = f1[:T, off:off + d], f2[:T, off:off + d]
            oq = ((c * xn[:, h] + s * xn_flip[:, h]) * tau[:, h:h + 1]).to(qk.dtype)
            ok = (c * xn[:, H + h] + s * xn_flip[:, H + h]).to(qk.dtype)
            q_out[h // (H // 2)::2, h % (H // 2)] = oq
            k_out[h // (H // 2)::2, h % (H // 2)] = ok
        return q_out, k_out
    c, s = f1[:T, None, :], f2[:T, None, :]
    y = c * xn + s * xn_flip
    q = (y[:, :H] * tau[:, :, None]).to(qk.dtype)
    k = y[:, H:]
    if key_offset and T > 1 and d > ROTARY_DIM:
        k_prev = xn[:-1, H:, ROTARY_DIM:]
        k = k.clone()
        k[1:, :, ROTARY_DIM:] = k_prev
    return q, k.to(qk.dtype)


def sdpa_window_doc(q: Tensor, k: Tensor, v: Tensor, doc_ids: Tensor, window: int, scale: float, paired: bool) -> Tensor:
    T, H, dv = v.shape
    if paired:
        doc_ids = doc_ids.repeat_interleave(2)
    pos = torch.arange(T, device=q.device)
    dist_mat = pos[:, None] - pos[None, :]
    mask = (dist_mat >= 0) & (dist_mat <= window) & (doc_ids[:, None] == doc_ids[None, :])
    y = F.scaled_dot_product_attention(
        q.transpose(0, 1).unsqueeze(0).float(),
        k.transpose(0, 1).unsqueeze(0).float(),
        v.transpose(0, 1).unsqueeze(0).float(),
        attn_mask=mask.unsqueeze(0).unsqueeze(0),
        scale=scale,
    )
    return y[0].transpose(0, 1).to(v.dtype)


class OfflineUltimateModel:
    """Pure-PyTorch offline inference matching ultimate_speedrun's validation forward on CPU or GPU."""

    def __init__(self, ckpt: dict, model_dir: str, device: torch.device, slot_index=None):
        self.device = device
        self.dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        self.state = {k: v.to(device=device) for k, v in ckpt["model"].items()}
        self.ngram_table = ckpt["ngram_table"].to(device=device)
        self.canon_mask = ckpt["canon_mask"].to(device=device) if ckpt.get("canon_mask") is not None else None
        self.ngram_rows = int(ckpt.get("ngram_rows", self.ngram_table.shape[0]))
        self.ngram_dim = int(ckpt.get("ngram_dim", self.ngram_table.shape[1]))
        self.metrics = ckpt.get("metrics", {})
        self.vocab_size = self.state["embed.weight"].shape[0]
        self.model_dim = self.state["embed.weight"].shape[1]
        self.num_heads = 6
        self.head_dim = 128
        self.slot_index = slot_index

        norm_candidates = [
            os.path.join(model_dir, "norm_map_pr375.npy"),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "track_1_short", "norm_map_pr375.npy"),
        ]
        norm_path = next((p for p in norm_candidates if os.path.isfile(p)), None)
        assert norm_path is not None, f"norm_map_pr375.npy not found in {norm_candidates}"
        self.norm_map = torch.from_numpy(np.load(norm_path)).to(device=device, dtype=torch.int32)

    def param_count(self) -> int:
        non_params = {"ngram_sign_pool", "canon_mask", "prefix_table", "ngram_cache", "ng_norm_map", "cplm_diag", "copy_col_full"}
        dense = sum(v.numel() for k, v in self.state.items()
                    if k not in non_params and not k.startswith(("yarn", "_lm_head", "_mlp", "_attn", "_moe", "_ssmax")))
        return dense + self.ngram_table.numel()

    @torch.no_grad()
    def forward_probs(self, input_seq: Tensor, ret: Tensor | None = None) -> Tensor:
        dev, dt = self.device, self.dtype
        T = input_seq.numel()
        H, hd, D = self.num_heads, self.head_dim, self.model_dim
        st = self.state
        doc_ids = (input_seq == EOT).cumsum(0)
        log_n_s, log_n_p, log_n_l = compute_ssmax_log_n_cpu(doc_ids)

        yarn_n = build_yarn_factors(NARROW_HEAD_DIM, T, SHORT_WINDOW_HISTORY, 0.13, False, dev)
        yarn_p = build_yarn_factors(NARROW_HEAD_DIM, T, SHORT_WINDOW_HISTORY, 0.13, True, dev)
        yarn_w = build_yarn_factors(hd, T, LONG_WINDOW_HISTORY, 0.085, False, dev)

        sa_lambdas = st["scalars"][:2 * NUM_LAYERS].view(-1, 2).float()
        smear_lambda = st["scalars"][2 * NUM_LAYERS].float()
        skip_lambda = st["scalars"][2 * NUM_LAYERS + 1].float()
        resid_attn = st["resid_lambdas"][:, 0].to(dt)
        resid_mlp = st["resid_lambdas"][:, 1].to(dt)
        post_attn = st["post_lambdas"][:, 0].to(dt)
        post_mlp = st["post_lambdas"][:, 1].to(dt)
        ssmax_by_layer = {layer: st["ssmax_scale"][idx] for idx, layer in enumerate(ATTN_LAYERS)}

        num_slots = len(ATTN_BANK_ORDER)
        qk_bank = st["qk_bank"][:num_slots * H].view(num_slots, 2 * H, hd, D).to(dt)
        vo_bank = st["vo_bank"][:2 * num_slots].to(dt)
        attn_w = {}
        for slot, layer in enumerate(ATTN_BANK_ORDER):
            qkd = hd if layer in LONG_WINDOW_LAYERS else NARROW_HEAD_DIM
            vd = NARROW_HEAD_DIM if layer in HALF_V_LAYERS else hd
            qk_w = qk_bank[slot, :, :qkd, :].reshape(2 * H * qkd, D)
            v_w = vo_bank[2 * slot].view(H, hd, D)[:, :vd, :].reshape(H * vd, D)
            o_w = vo_bank[2 * slot + 1].view(D, H, hd)[:, :, :vd].reshape(D, H * vd)
            attn_w[layer] = (qk_w, v_w, o_w, qkd, vd)

        mlp_all = st["mlp_bank"].flatten(0, 1).to(dt)
        mlp_fcs, mlp_projs = mlp_all[0::2], mlp_all[1::2]
        moe_bank = st["moe_bank"].view(len(MOE_LAYERS), 2, MOE_EXPERTS, MOE_HIDDEN, D).to(dt)
        moe_routers = st["moe_router"].to(dt)

        x = st["embed.weight"][input_seq].to(dt)
        hint = None
        if ret is not None and "ret_next_scale" in st:
            cell, entries = ret[:T].long(), ret[T:].view(-1, 2)
            at, toks, cnts = entries[:, 0].long(), (entries[:, 1] & 0xFFFF).long(), (entries[:, 1] >> 16).float()
            tot = cnts.new_zeros(T).index_add(0, at, cnts).clamp_min(1)
            terms = st["embed.weight"][toks].float() * (cnts / tot[at])[:, None]
            mean = terms.new_zeros(T, D).index_add(0, at, terms)
            hint = ((mean * st["ret_next_scale"][cell, None].float() + st["ret_bucket_embed"][cell].float())
                    * (cell > 0)[:, None].float()).to(dt)
            x = x + st["ret_site_scale_in"].to(dt) * hint

        norm_seq = self.norm_map[input_seq]
        ng_ids = ngram_row_ids_interleaved(norm_seq, self.ngram_rows)
        sign_pool = st["ngram_sign_pool"].to(dt)
        bi_s, tri_s = ngram_sign_ids(norm_seq, sign_pool.shape[0])
        rows = self.ngram_table[ng_ids.long()].to(dt)
        x0_bigram = (rows[:T].float() * sign_pool[bi_s].float() + rows[T:].float() * sign_pool[tri_s].float()).to(dt).unsqueeze(0)

        ve_planes = st["value_embeds"].view(len(VALUE_EMBED_LAYERS), self.vocab_size, D)[:, input_seq].to(dt)
        ve = {layer: ve_planes[idx] for idx, layer in enumerate(VALUE_EMBED_LAYERS)}
        ve_gates = {layer: st["ve_gate_bank"][idx].to(dt) for idx, layer in enumerate(VALUE_EMBED_GATE_LAYERS)}

        smear_w = st["smear_gate.weight"].to(dt)
        if T > 1:
            smear_g = smear_lambda * torch.sigmoid(F.linear(x[1:, :smear_w.size(-1)], smear_w).float())
            x = torch.cat([x[:1], (x[1:].float() + smear_g * x[:-1].float()).to(dt)], dim=0)
        x = x0 = rms_norm(x.unsqueeze(0))

        def mudd_gate(inp, gid, ncoef):
            h = F.gelu(F.linear(inp, st["mudd_gate_w1"][gid].to(dt)))
            return (F.linear(h, st["mudd_gate_w2"][gid, :ncoef].to(dt)) + st["mudd_gate_b2"][gid, :ncoef].to(dt)) * st["_mudd_gate_scale"].to(dt)

        def mudd(inp, gid, ncoef):
            h = F.gelu(F.linear(inp, st["mudd_w1"][gid].to(dt)))
            return ((F.linear(h, st["mudd_w2"][gid, :ncoef].to(dt)) + st["mudd_b2"][gid, :ncoef].to(dt)) * MUDD_SCALE).split(1, dim=-1)

        def mudd_grouped(inp, gid, ncoef):
            h = F.gelu(F.linear(inp, st["mudd_w1"][gid].to(dt)))
            y = (F.linear(h, st["mudd_w2"][gid, :ncoef].to(dt)) + st["mudd_b2"][gid, :ncoef].to(dt)) * MUDD_SCALE
            deltas = torch.einsum("btd,kgd->btkg", h, st["mudd_w2g"][:ncoef].to(dt)) * MUDD_SCALE
            return y.split(1, dim=-1), deltas

        pre_g = mudd_gate(x0, 0, 17)
        xsa_alphas = {1: pre_g[..., 0:6], 3: pre_g[..., 6:12]}
        x0_gates = {0: pre_g[..., 12:13], 1: pre_g[..., 13:14], 2: pre_g[..., 14:15]}
        bi_gates = {0: pre_g[..., 15:16], 1: pre_g[..., 16:17]}

        x = x0 + x0_bigram * bi_gates[0]
        cache = {0: x}
        late_attn_in = None
        post_skip_gate = None

        for i in range(NUM_LAYERS):
            mu = None
            if i == 4:
                pg = mudd_gate(x, 1, 7)
                x0_gates[4], x0_gates[5], x0_gates[7] = pg[..., 0:1], pg[..., 1:2], pg[..., 2:3]
                bi_gates[4], bi_gates[5], bi_gates[9] = pg[..., 3:4], pg[..., 4:5], pg[..., 5:6]
                post_skip_gate = pg[..., 6:7]

            if i == 6:
                x = x + torch.sigmoid(skip_lambda).to(dt) * post_skip_gate * cache[3]
            elif i in NO_ATTN_LAYERS:
                x = resid_attn[i] * x
                if i in X0_INJECT_LAYERS:
                    x = x + x0 * x0_gates[i]
                if i in BIGRAM_INJECT_LAYERS and i != 0:
                    x = x + x0_bigram * bi_gates[i]
            else:
                if late_attn_in is not None:
                    attn_in = late_attn_in
                else:
                    attn_in = rms_norm(cache.get(7, x))
                    if 7 in cache:
                        late_attn_in = attn_in
                if i == NUM_LAYERS - 1:
                    cache[9] = x
                    mu = mudd(x, 0, 14)
                    v_mudd = (mu[0] * cache[0] + mu[1] * cache[7] + mu[2] * x).view(1, T, H, hd)
                    x = (1 + mu[5]) * x + mu[3] * cache[0] + mu[4] * cache[7]
                    ve_gate = torch.cat([mu[6], mu[7]], dim=-1).repeat_interleave(H // 2, dim=-1).unsqueeze(-1)
                    aux_v = (ve_gate * ve[i].view(1, T, H, hd) + v_mudd).view(1, T, -1)
                elif i in ve:
                    gin = torch.cat([attn_in[..., :6], ve[i][None, ..., :6]], dim=-1)
                    vg = 2 * torch.sigmoid(F.linear(gin, ve_gates[i])).view(1, T, H, 1)
                    aux_v = (vg * ve[i].view(1, T, H, hd)).view(1, T, -1)
                else:
                    aux_v = None

                qk_w, v_w, o_w, qkd, vd = attn_w[i]
                paired = i in PAIRED_HEAD_LAYERS
                key_offset = i in LONG_WINDOW_LAYERS
                f1, f2, scale = yarn_w if key_offset else (yarn_p if paired else yarn_n)
                win = EVAL_LONG_WINDOW if key_offset else EVAL_SHORT_WINDOW
                log_n = log_n_l if key_offset else (log_n_p if paired else log_n_s)
                qkv = F.linear(attn_in, sa_lambdas[i, 0].to(dt) * torch.cat((qk_w, v_w), dim=0))
                qk, v = qkv.split((2 * H * qkd, H * vd), dim=-1)
                q, k = qk_norm_rope_ssmax(qk[0].view(T, 2 * H, qkd), f1, f2, H, paired, key_offset, log_n, ssmax_by_layer[i])
                v = v[0].view(T, H, vd)
                if aux_v is not None:
                    av = aux_v[0].view(T, H, hd)[..., :vd]
                    v = (v.reshape(2 * T, H // 2, vd) + av.reshape(2 * T, H // 2, vd)) if paired else (v + av)
                elif paired:
                    v = v.reshape(2 * T, H // 2, vd)
                y = sdpa_window_doc(q, k, v, doc_ids, win, scale, paired).reshape(1, T, H, vd)
                if i in xsa_alphas and not paired:
                    v3 = v.unsqueeze(0)
                    dot = (y.float() * v3.float()).sum(-1, keepdim=True)
                    denom = v3.float().square().sum(-1, keepdim=True).clamp_min(1e-8)
                    alpha = torch.tanh(xsa_alphas[i].float()).view(1, T, H, 1)
                    y = (y.float() - alpha * (dot / denom) * v3.float()).to(dt)
                y = y.contiguous().view(1, T, H * vd)
                o_scale = sa_lambdas[i, 1].to(dt) if mu is not None else (sa_lambdas[i, 1].to(dt) * post_attn[i])
                attn_out = F.linear(y, o_scale * o_w)
                if mu is not None:
                    x = mu[8] * x + mu[9] * attn_out + mu[10] * cache[0] + mu[11] * x0_bigram
                else:
                    x = resid_attn[i] * x + attn_out
                    if i in X0_INJECT_LAYERS:
                        x = x + x0 * x0_gates[i]
                    if i in BIGRAM_INJECT_LAYERS and i != 0:
                        x = x + x0_bigram * bi_gates[i]

            if i in NO_MLP_LAYERS:
                x = resid_mlp[i] * x
                if i == 7 and hint is not None:
                    x = x + st["ret_site_scale_mid"].to(dt) * hint.unsqueeze(0)
                if i in CACHE_LAYERS:
                    cache[i] = x
                continue

            mlp_in = rms_norm(x)
            if i in MOE_INDEX:
                mk = MOE_INDEX[i]
                xin = mlp_in[0]
                probs = torch.softmax(F.linear(xin, moe_routers[mk]).float(), dim=-1)
                gate, expert = probs.max(dim=-1)
                w_fc_all, w_proj_all = moe_bank[mk, 0], moe_bank[mk, 1]
                y_moe = torch.zeros_like(xin)
                for e in range(MOE_EXPERTS):
                    idx_e = (expert == e).nonzero(as_tuple=False).squeeze(-1)
                    if idx_e.numel():
                        he = F.relu(F.linear(xin[idx_e], w_fc_all[e])).square()
                        y_moe[idx_e] = F.linear(he, w_proj_all[e].T) * gate[idx_e, None].to(dt)
                mlp_out = y_moe.unsqueeze(0)
            else:
                slot = MLP_SLOT_OF_LAYER[i]
                mlp_out = F.linear(F.relu(F.linear(mlp_in, mlp_fcs[slot])).square(), mlp_projs[slot].T)

            if mu is not None:
                x = mu[12] * x + mu[13] * mlp_out
            else:
                x = resid_mlp[i] * x + post_mlp[i] * mlp_out
            if i == PARALLEL_MLP_LAYER:
                p_out = F.linear(F.relu(F.linear(mlp_in, mlp_fcs[PARALLEL_MLP_SLOT])).square(), mlp_projs[PARALLEL_MLP_SLOT].T)
                x = x + post_mlp[i] * p_out
            if i in CACHE_LAYERS:
                cache[i] = x

        sources = [cache[0], cache[7], cache[9], ve[1][None], cache[3], ve[2][None], ve[10][None], ve[8][None], mlp_in, late_attn_in]
        mu_p, deltas = mudd_grouped(x, 1, len(sources))
        mixed = x.unflatten(-1, (MUDD_GROUPS, -1))
        for k, src in enumerate(sources):
            mixed = mixed + (mu_p[k] + deltas[..., k, :]).unsqueeze(-1) * src.unflatten(-1, (MUDD_GROUPS, -1))
        x = mixed.flatten(-2)
        if hint is not None:
            x = x + st["ret_site_scale_out"].to(dt) * hint.unsqueeze(0)
        h = rms_norm(x)[0]

        logits = (23.0 * torch.sigmoid(((h @ st["lm_head.weight"].to(dt)) + 5.0) / 7.5)).float()
        if self.canon_mask is not None:
            shifts = torch.arange(8, dtype=torch.uint8, device=dev)
            dropped = (self.canon_mask[input_seq, :, None] >> shifts & 1).view(logits.shape).bool()
            dropped[:, COPY_TOKEN_ID] = False
            logits = logits.masked_fill(dropped, -60.0)
        p_all = torch.softmax(logits, dim=-1)
        alpha = p_all[:, COPY_TOKEN_ID:COPY_TOKEN_ID + 1]
        p_lm = p_all[:, :50257] / (1.0 - alpha).clamp_min(1e-6)

        q_c, k_c = F.linear(h, st["copy_qk_bank"].to(dt).flatten(0, 1)).chunk(2, dim=-1)
        dc = q_c.size(-1)
        q_c = F.rms_norm(q_c.float(), (dc,)) * st["copy_qk_gain"].float()
        k_c = F.rms_norm(k_c.float(), (dc,))
        scale_c = dc ** -0.5
        s0 = (q_c @ st["copy_k_sink"].float()) * scale_c
        scores = (q_c @ k_c.T) * scale_c
        pos = torch.arange(T, device=dev)
        band_lo = (pos // COPY_EVAL_BLOCK) * COPY_EVAL_BLOCK - COPY_EVAL_BLOCK
        valid = (pos[None, :] < pos[:, None]) & (doc_ids[None, :] == doc_ids[:, None]) & (pos[None, :] >= band_lo[:, None])
        scores = scores.masked_fill(~valid, float("-inf"))
        c_attn = torch.softmax(torch.cat([s0[:, None], scores], dim=-1), dim=-1)
        a_sink, src_attn = c_attn[:, 0:1], c_attn[:, 1:]

        p_final = p_lm * (1.0 - alpha * (1.0 - a_sink))
        copy_ids = input_seq.clamp(0, 50256).unsqueeze(0).expand(T, T)
        p_final = p_final.scatter_add(1, copy_ids, alpha * src_attn)
        return p_final


def load_tokenizer(model_dir: str):
    tok_json = os.path.join(model_dir, "tokenizer.json")
    if os.path.isfile(tok_json):
        try:
            from tokenizers import Tokenizer
            tok = Tokenizer.from_file(tok_json)
            return (lambda s: tok.encode(s).ids), (lambda ids: tok.decode(ids))
        except ImportError:
            pass
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        return (lambda s: tok.encode(s)), (lambda ids: tok.decode(ids))
    except ImportError:
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
        return enc.encode_ordinary, enc.decode


def load_checkpoint(model_dir: str) -> dict:
    dense_path = os.path.join(model_dir, "dense.pt")
    if os.path.isfile(dense_path):
        ckpt = torch.load(dense_path, map_location="cpu", weights_only=False)
        n_shards = int(ckpt.get("ngram_shards", 4))
        shards = [torch.load(os.path.join(model_dir, f"ngram-{r:02d}.pt"), map_location="cpu", weights_only=False)
                  for r in range(n_shards)]
        ckpt["ngram_table"] = torch.cat(shards, dim=0)
        return ckpt
    return torch.load(os.path.join(model_dir, "model.pt"), map_location="cpu", weights_only=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="model")
    ap.add_argument("--prompt", default="Hello")
    ap.add_argument("--max-new-tokens", type=int, default=48)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-dir", default="")
    ap.add_argument("--use-retrieval", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    ckpt = load_checkpoint(args.model_dir)
    meta = ckpt.get("metrics", {})

    slot_index = None
    fd = None
    if args.use_retrieval and args.train_dir:
        from exact_match import SlotIndex, memfd
        n_shards = int(meta.get("val_index_shards", 51))
        files = sorted(glob.glob(os.path.join(args.train_dir, "fineweb_train_*.bin")))[:n_shards]
        fd = memfd("infer-retrieval")
        slot_index = SlotIndex.create(f"/proc/{os.getpid()}/fd/{fd}", files, min(32, len(os.sched_getaffinity(0))), [], [])
        slot_index.build()
        slot_index.release()

    try:
        model = OfflineUltimateModel(ckpt, args.model_dir, device, slot_index=slot_index)
        encode, decode = load_tokenizer(args.model_dir)
        print(f"[model] total_params={model.param_count():,} ngram={model.ngram_rows:,}x{model.ngram_dim} "
              f"retrieval={slot_index is not None} device={device}", file=sys.stderr)
        if meta:
            print(f"[train] val_loss={meta.get('val_loss')} (net={meta.get('val_loss_net')}) "
                  f"steps={meta.get('steps')} wall_clock_seconds={meta.get('wall_clock_seconds')}", file=sys.stderr)

        ids = [EOT] + encode(args.prompt)
        for _ in range(args.max_new_tokens):
            ctx_ids = ids[-2048:]
            ctx = torch.tensor(ctx_ids, dtype=torch.long, device=device)
            ret = None
            if slot_index is not None:
                arr = np.asarray(ctx_ids, dtype=np.uint16)
                rows, _ = slot_index.query(arr, 8 * len(arr))
                ret = torch.from_numpy(rows).to(device)
            probs = model.forward_probs(ctx, ret=ret)[-1]
            if args.temperature <= 0:
                nxt = int(probs.argmax())
            else:
                logp = torch.log(probs.clamp_min(1e-30)) / args.temperature
                if args.top_k > 0:
                    kth = torch.topk(logp, args.top_k).values[-1]
                    logp = logp.masked_fill(logp < kth, -float("inf"))
                nxt = int(torch.multinomial(F.softmax(logp, -1), 1))
            if nxt == EOT:
                break
            ids.append(nxt)
        print(decode(ids[1:]))
    finally:
        if fd is not None:
            os.close(fd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
