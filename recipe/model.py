"""Course adaptation of the Modded-NanoGPT ANVIL2 architecture.

Architecture adapted from Keller Jordan and contributors, commit
4f5270e5753b432a10d012bef3b2c4ca2d933707. Copyright (c) 2024 Keller Jordan.
The upstream MIT terms are included in LICENSE.
"""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from anvil_attention import Attention, document_offsets


ATTENTION_LAYERS = (0, 1, 2, 3, 5, 8, 10)
VALUE_LAYERS = (1, 2, 8, 10)
INPUT_RESIDUAL_LAYERS = (0, 1, 2, 4, 5, 7)
LEXICAL_RESIDUAL_LAYERS = (1, 4, 5, 9)


@dataclass
class Config:
    vocab_size: int = 50257
    adaptive_cutoffs: tuple[int, ...] = ()
    block_size: int = 2048
    eos_token: int = 50256
    n_embd: int = 768
    n_head: int = 6
    rotary_width: int = 64
    mlp_hidden: int = 2816
    mixer_rank: int = 64
    mixer_groups: int = 12
    pair_buckets: int = 262144
    trigram_buckets: int = 262144
    lexical_table_shapes: tuple[tuple[int, int], tuple[int, int]] | None = None
    sign_rows: int = 8192
    early_context: int = 512
    early_short_window: int = 128
    early_long_window: int = 384
    short_window: int = 384
    long_window: int = 896
    eval_long_window: int = 2560
    attention_backend: str = "aten"
    training_window_history: tuple[tuple[int, int], ...] = ()
    sparse_beta2: float = 0.95
    sparse_communication_bf16: bool = True
    sparse_packed_communication: bool = False
    sparse_fused_update: bool = False
    sparse_grouped_communication: bool = True
    sparse_update_every: int = 4
    sparse_accumulation_bf16: bool = True
    fp8_dense: str = "none"
    triton_relu_squared: bool = True
    triton_qk_rotary: bool = False
    triton_residual_norm: bool = False
    triton_post_mixer: bool = False
    fp8_head_dual_layout: bool = False
    triton_residual_blend: bool = False

    @property
    def lexical_shapes(self):
        if self.lexical_table_shapes is None:
            return (self.pair_buckets, self.n_embd), (self.trigram_buckets, self.n_embd)
        return self.lexical_table_shapes


def residual_blend(base, update, base_gain, update_gain):
    return base_gain * base + update_gain * update


def rms(x):
    return F.rms_norm(x, (x.size(-1),), eps=1.1920928955078125e-7)


def lexical_indices(tokens, starts, config):
    # Upstream row and independent sign hashes use wrapped int32 arithmetic.
    (pair_buckets, _), (trigram_buckets, _) = config.lexical_shapes
    current = tokens.int()
    previous = F.pad(current[:, :-1], (1, 0))
    previous2 = F.pad(current, (2, 0))[:, :-2]
    pair_hash = (36313 * current) ^ (27191 * previous)
    trigram_hash = (17351 * current) ^ (60961 * previous) ^ (45259 * previous2)
    pair_sign = ((48271 * current) ^ (30011 * previous)) % config.sign_rows
    trigram_sign = ((58699 * current) ^ (39779 * previous) ^ (26801 * previous2)) % config.sign_rows
    pair_id = (pair_hash % (pair_buckets - 1)).masked_fill(starts, pair_buckets - 1)
    short_history = starts | F.pad(starts[:, :-1], (1, 0), value=True)
    trigram_id = (trigram_hash % (trigram_buckets - 1)).masked_fill(short_history, trigram_buckets - 1)
    return pair_id, trigram_id, pair_sign, trigram_sign


def softcap(logits):
    return 23 * torch.sigmoid((logits.float() + 5) / 7.5)


def lexical_table(buckets, width):
    weight = torch.zeros(buckets, width)
    return nn.Embedding.from_pretrained(weight, freeze=False, padding_idx=buckets - 1, sparse=True)


class Mixer(nn.Module):
    def __init__(self, width, rank, initial, groups=0, fused=False):
        super().__init__()
        self.read = nn.Linear(width, rank, bias=False)
        self.coefficients = nn.Linear(rank, len(initial), bias=True)
        self.groups = groups
        self.fused = fused
        self.group_delta = nn.Linear(rank, len(initial) * groups, bias=False) if groups else None
        nn.init.zeros_(self.coefficients.weight)
        with torch.no_grad():
            self.coefficients.bias.copy_(self.coefficients.bias.new_tensor(initial) / 0.1)
        if self.group_delta is not None:
            nn.init.zeros_(self.group_delta.weight)

    def forward(self, x):
        latent = F.gelu(self.read(x))
        return self.coefficients(latent) * 0.1

    def mix_sources(self, x, sources):
        latent = F.gelu(self.read(x))
        coefficients = self.coefficients(latent) * 0.1
        deltas = self.group_delta(latent).unflatten(-1, (len(sources), self.groups)) * 0.1
        if self.fused and x.is_cuda:
            from triton_post_mixer import fused_post_mix
            output = fused_post_mix(x, coefficients, deltas, sources)
            if output is not None:
                return output
        grouped = x.unflatten(-1, (self.groups, -1))
        for index, source in enumerate(sources):
            gain = coefficients[..., index:index + 1] + deltas[..., index, :]
            grouped = grouped + gain.unsqueeze(-1) * source.unflatten(-1, (self.groups, -1))
        return grouped.flatten(-2)


class MLP(nn.Module):
    def __init__(self, config, linear):
        super().__init__()
        self.up = linear(config.n_embd, config.mlp_hidden, bias=False)
        self.down = linear(config.mlp_hidden, config.n_embd, bias=False)
        self.fused_relu = config.triton_relu_squared
        bound = math.sqrt(3) * 0.5 * config.n_embd ** -0.5
        nn.init.uniform_(self.up.weight, -bound, bound)
        nn.init.zeros_(self.down.weight)

    def forward(self, x):
        expanded = self.up(x)
        if self.fused_relu and expanded.is_cuda and expanded.dtype == torch.bfloat16:
            from triton_relu_squared import relu_squared
            activated = relu_squared(expanded)
        else:
            activated = F.relu(expanded).square()
        return self.down(activated)


class Block(nn.Module):
    def __init__(self, config, index, attention_linear, mlp_linear):
        super().__init__()
        self.attention = (Attention(config, index, attention_linear) if index in ATTENTION_LAYERS else None)
        self.mlp = MLP(config, mlp_linear) if index != 7 else None
        self.parallel_mlp = MLP(config, mlp_linear) if index == 8 else None
        self.value = (nn.Embedding(config.vocab_size, config.n_embd, sparse=True)
                      if index in VALUE_LAYERS else None)
        self.value_gate = nn.Linear(12, config.n_head, bias=False) if index in (1, 2, 8) else None
        if self.value is not None:
            nn.init.normal_(self.value.weight, std=0.01)
        if self.value_gate is not None:
            nn.init.zeros_(self.value_gate.weight)
        if self.attention is not None:
            bound = math.sqrt(3) * 0.5 * config.n_embd ** -0.5
            nn.init.uniform_(self.attention.qkv.weight, -bound, bound)
            nn.init.uniform_(self.attention.out.weight, -bound, bound)


class Model(nn.Module):
    supports_training_head = True
    supports_eval_head = True
    supports_aligned_eval_head = True
    supports_sampled_head = True

    def __init__(self, config):
        super().__init__()
        if type(config.triton_qk_rotary) is not bool:
            raise ValueError("triton_qk_rotary must be a boolean")
        if type(config.triton_residual_norm) is not bool:
            raise ValueError("triton_residual_norm must be a boolean")
        if type(config.triton_post_mixer) is not bool:
            raise ValueError("triton_post_mixer must be a boolean")
        if type(config.fp8_head_dual_layout) is not bool:
            raise ValueError("fp8_head_dual_layout must be a boolean")
        if type(config.triton_residual_blend) is not bool:
            raise ValueError("triton_residual_blend must be a boolean")
        if config.n_head < 2 or config.n_head % 2 or config.n_embd % config.n_head or config.n_embd < 12:
            raise ValueError("ANVIL2 requires an even number of heads that divide the model width")
        if not 2 <= config.rotary_width <= config.n_embd // config.n_head or config.rotary_width % 2:
            raise ValueError("The rotary width must be even and fit inside each attention head")
        if config.mixer_groups < 1 or config.n_embd % config.mixer_groups:
            raise ValueError("The MUDD groups must divide the model width")
        phrase_shapes = config.lexical_shapes
        if len(phrase_shapes) != 2 or config.sign_rows < 1 or any(
            not isinstance(shape, (tuple, list)) or len(shape) != 2 or any(type(size) is not int for size in shape)
            or not (2 <= shape[0] <= 2**31 and 1 <= shape[1] <= config.n_embd)
            for shape in phrase_shapes
        ):
            raise ValueError("Expected two lexical tables with a padding row and widths up to the model width")
        if config.fp8_dense not in ("none", "mlp", "all"):
            raise ValueError("fp8_dense must be none, mlp or all")
        if config.attention_backend not in ("aten", "fa3"):
            raise ValueError("attention_backend must be aten or fa3")
        if min(config.early_short_window, config.early_long_window, config.short_window,
               config.long_window, config.eval_long_window) < 1:
            raise ValueError("Attention windows must be positive")
        self.config = config
        width, heads, rank = config.n_embd, config.n_head, config.mixer_rank
        attention_linear = mlp_linear = nn.Linear
        if config.fp8_dense != "none":
            from fp8_linear import FP8Linear
            mlp_linear = FP8Linear
            if config.fp8_dense == "all":
                attention_linear = FP8Linear

        self.token = nn.Embedding(config.vocab_size, width)
        nn.init.normal_(self.token.weight, std=0.005)
        pair_shape, trigram_shape = phrase_shapes
        self.pair = lexical_table(*pair_shape)
        self.trigram = lexical_table(*trigram_shape)
        self.register_buffer("lexical_signs", torch.randn(config.sign_rows, width).sign().to(torch.bfloat16))
        self.smear_gate = nn.Linear(12, 1, bias=False)
        nn.init.zeros_(self.smear_gate.weight)
        self.smear_gain = nn.Parameter(torch.zeros(()))
        self.skip_bias = nn.Parameter(torch.tensor(-1.5))
        self.blocks = nn.ModuleList(Block(config, index, attention_linear, mlp_linear) for index in range(11))

        residual_scale = math.sqrt(1.1)
        self.residual_gains = nn.Parameter(torch.full((11, 2), residual_scale))
        self.output_gains = nn.Parameter(torch.ones(11, 2))
        self.pre_gates = Mixer(width, rank, [0.] * (2 * heads) + [0.25] * heads + [0., 0.05] * 4)
        self.post_gates = Mixer(width, rank, [0.25] * heads + [0., 0.05] * 5 + [0.5])
        self.last_gates = Mixer(width, rank, [0.] * 6 + [2., 2., residual_scale, 1., 0., 0.05, residual_scale, 1.])
        self.post_residual = Mixer(width, rank, [0., -0.5] + [0.] * 8, groups=config.mixer_groups,
                                   fused=config.triton_post_mixer)
        self.lexical_projection = None
        if pair_shape[1] != width or trigram_shape[1] != width:
            # Keep shared initialization and subsequent draws paired with the control.
            with torch.random.fork_rng(devices=[]):
                self.lexical_projection = nn.Linear(pair_shape[1] + trigram_shape[1], width, bias=False)

        self.adaptive_head = None
        if config.adaptive_cutoffs:
            from adaptive_head import AdaptiveHead
            self.adaptive_head = AdaptiveHead(config.vocab_size, width, config.adaptive_cutoffs)

    def sparse_tables(self):
        return (self.pair, self.trigram, *(self.blocks[index].value for index in VALUE_LAYERS))

    def dense_parameters(self):
        sparse_ids = {id(table.weight) for table in self.sparse_tables()}
        return (param for param in self.parameters() if id(param) not in sparse_ids)

    def matrix_parameters(self):
        # Local Muon serves the backbone matrices. Adam handles the small gates and tied head.
        return [module.weight for block in self.blocks for module in block.modules()
                if isinstance(module, nn.Linear) and module is not block.value_gate]

    def window_histories(self, length):
        config = self.config
        if config.training_window_history:
            short, long = zip(*config.training_window_history)
            return short, long
        short = (config.early_short_window, config.short_window)
        long = (config.early_long_window, config.long_window)
        if self.training and length <= config.early_context:
            return short[:1], long[:1]
        if not self.training:
            long = (*long, config.eval_long_window)
        return short, long

    def hidden(self, tokens, *, attention_offsets=None, max_attention_length=None, training_context=None):
        config = self.config
        normalize = rms
        if config.triton_residual_norm and tokens.is_cuda:
            from triton_rms import norm as normalize
        blend = residual_blend
        if config.triton_residual_blend and tokens.is_cuda:
            from triton_residual_blend import residual_blend as blend
        starts = tokens.eq(config.eos_token)
        starts[:, 0] = True
        backend = config.attention_backend if self.training else "aten"
        offsets = (document_offsets(starts, backend=backend)
                   if attention_offsets is None else attention_offsets)
        context = tokens.size(-1) if training_context is None else training_context
        short_history, long_history = self.window_histories(context)
        long_mask = long_history[-1] if self.training else config.eval_long_window
        x = self.token(tokens)
        if torch.is_autocast_enabled(x.device.type):
            x = x.to(torch.get_autocast_dtype(x.device.type))

        pair, trigram, pair_sign, trigram_sign = lexical_indices(tokens, starts, config)
        if self.lexical_projection is None:
            lexical = (self.pair(pair).to(x.dtype) * self.lexical_signs[pair_sign].to(x.dtype)
                       + self.trigram(trigram).to(x.dtype) * self.lexical_signs[trigram_sign].to(x.dtype))
        else:
            pair_signs = self.lexical_signs[:, :self.pair.embedding_dim][pair_sign].to(x.dtype)
            trigram_signs = self.lexical_signs[:, :self.trigram.embedding_dim][trigram_sign].to(x.dtype)
            pair_values = self.pair(pair).to(x.dtype) * pair_signs
            trigram_values = self.trigram(trigram).to(x.dtype) * trigram_signs
            lexical = self.lexical_projection(torch.cat((pair_values, trigram_values), dim=-1))
        values = {index: self.blocks[index].value(tokens).to(x.dtype) for index in VALUE_LAYERS}
        previous = F.pad(x[:, :-1], (0, 0, 1, 0))
        smear = self.smear_gain.to(x.dtype) * self.smear_gate(x[..., :12]).sigmoid()
        initial = normalize(x + smear * previous * (~starts).unsqueeze(-1))

        heads, head_width = config.n_head, config.n_embd // config.n_head
        pre = self.pre_gates(initial)
        exclusion_1, exclusion_3, attention_3, pre_injections = pre.split((heads, heads, heads, 8), dim=-1)
        attn_gates = {3: attention_3}
        exclusion_gates = {1: exclusion_1, 3: exclusion_3}
        injections = dict(zip(range(4), pre_injections.split(2, dim=-1)))
        x = initial + lexical * injections[0][..., 1:2]
        cache = {0: x}

        for index, block in enumerate(self.blocks):
            if index == 4:
                post = self.post_gates(x)
                attn_gates[10], post_injections, skip = post.split((heads, 10, 1), dim=-1)
                injections.update(zip((4, 5, 7, 8, 9), post_injections.split(2, dim=-1)))

            residual_attention, residual_mlp = self.residual_gains[index].to(x.dtype).unbind()
            gain_attention, gain_mlp = self.output_gains[index].to(x.dtype).unbind()
            if index == 6:
                x = x + self.skip_bias.sigmoid().to(x.dtype) * skip * cache[3]
            elif index == 10:
                cache[9] = x
                mu = self.last_gates(x).split(1, dim=-1)
                v_mix = (mu[0] * cache[0] + mu[1] * cache[7] + mu[2] * x).unflatten(-1, (heads, head_width))
                ve_gain = torch.cat((mu[6], mu[7]), -1).repeat_interleave(heads // 2, -1).unsqueeze(-1)
                v_mix = v_mix + ve_gain * values[10].unflatten(-1, (heads, head_width))
                x = (1 + mu[5]) * x + mu[3] * cache[0] + mu[4] * cache[7]
                attended = block.attention(late_attention_input, starts, offsets, long_history, v_mix, attn_gates[10],
                                           window=long_mask, max_attention_length=max_attention_length)
                x = mu[8] * x + mu[9] * attended + mu[10] * cache[0] + mu[11] * lexical
                residual_mlp, gain_mlp = mu[12], mu[13]
            else:
                if index == 8:
                    late_attention_input = normalize(cache[7])
                if block.attention is not None:
                    attention_input = late_attention_input if index == 8 else normalize(x)
                    ve = None
                    if block.value_gate is not None:
                        value = values[index]
                        gate_input = torch.cat((attention_input[..., :6], value[..., :6]), -1)
                        gate = 2 * block.value_gate(gate_input).sigmoid().unsqueeze(-1)
                        ve = gate * value.unflatten(-1, (heads, head_width))
                    history = long_history if index == 3 else short_history
                    attended = block.attention(attention_input, starts, offsets, history, ve,
                                               attn_gates.get(index), exclusion_gates.get(index),
                                               window=long_mask if index == 3 else None,
                                               max_attention_length=max_attention_length)
                    x = blend(x, attended, residual_attention, gain_attention)
                else:
                    x = residual_attention * x
                if index in INPUT_RESIDUAL_LAYERS:
                    x = x + injections[index][..., :1] * initial
                if index in LEXICAL_RESIDUAL_LAYERS:
                    x = x + injections[index][..., 1:2] * lexical

            if block.mlp is not None:
                mlp_input = normalize(x)
                if index == 10:
                    x = residual_mlp * x + gain_mlp * block.mlp(mlp_input)
                else:
                    x = blend(x, block.mlp(mlp_input), residual_mlp, gain_mlp)
                if block.parallel_mlp is not None:
                    x = x + gain_mlp * block.parallel_mlp(mlp_input)
            else:
                x = residual_mlp * x
            if index in (3, 7):
                cache[index] = x

        sources = (cache[0], cache[7], cache[9], values[1], cache[3], values[2], values[10], values[8],
                   mlp_input, late_attention_input)
        return normalize(self.post_residual.mix_sources(x, sources))

    def forward(self, tokens, targets=None, *, last_only=False, sampled_vocabulary=None, eval_projection_weight=None,
                attention_offsets=None, max_attention_length=None, training_context=None):
        route = self.adaptive_head.route(targets) if self.adaptive_head is not None and targets is not None else None
        hidden = self.hidden(tokens, attention_offsets=attention_offsets,
                             max_attention_length=max_attention_length, training_context=training_context)
        if last_only:
            hidden = hidden[:, -1:]
        weight = self.token.weight
        if self.adaptive_head is not None:
            if route is None:
                return self.adaptive_head.full_log_probs(hidden, weight)
            return self.adaptive_head.loss(hidden, weight, route, prepared_weights=eval_projection_weight)
        if targets is not None and self.training and getattr(self, "training_head", None) is not None:
            from pointer_head import per_target
            return per_target(hidden, weight, targets, self.training_head.keywords["fp8"], sampled_vocabulary,
                              softcap=True, dual_layout=self.config.fp8_head_dual_layout).mean()
        if targets is not None and not self.training and getattr(self, "eval_head", None) is not None:
            return self.eval_head(hidden, weight, targets, projection_weight=eval_projection_weight, softcap=True)

        if sampled_vocabulary is None:
            logits = softcap(F.linear(hidden, weight))
        else:
            logits = softcap(F.linear(hidden, weight.index_select(0, sampled_vocabulary.ids)))
            negative = torch.arange(logits.size(-1), device=logits.device) >= sampled_vocabulary.positive_count
            logits = logits + negative.to(logits.dtype) * sampled_vocabulary.log_negative_weight
            targets = sampled_vocabulary.local_targets
        return logits if targets is None else F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
