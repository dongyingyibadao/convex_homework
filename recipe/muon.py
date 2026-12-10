"""Shard Muon or ANVIL2 matrix updates across synchronous DDP ranks.

The optional ANVIL2 matrix rules follow Modded-NanoGPT commit
4f5270e5753b432a10d012bef3b2c4ca2d933707, Copyright (c) 2024 Keller Jordan.
The MIT terms are included in LICENSE.
"""

from collections import defaultdict
import math
import torch
import torch.distributed as dist


def polar_batch(momentum):
    transpose = momentum.size(1) > momentum.size(2)
    x = momentum.mT if transpose else momentum
    norm = torch.linalg.vector_norm(x, dim=(-1, -2), keepdim=True)
    x = (x / norm.clamp_min(1e-12)).to(torch.bfloat16)
    for _ in range(5):
        gram = x @ x.mT
        poly = torch.baddbmm(gram, gram, gram, beta=-4.775, alpha=2.0315)
        x = torch.baddbmm(x, poly, x, beta=3.4445)
    return x.mT if transpose else x


def normalize_neurons(update, second_moment):
    update = update.float()
    power = update.square().mean(dim=-1, keepdim=True)
    second_moment.lerp_(power, 0.05)
    scaled = update * second_moment.clamp_min(1e-12).rsqrt()
    before = power.sum(dim=-2, keepdim=True)
    after = scaled.square().mean(dim=-1, keepdim=True).sum(dim=-2, keepdim=True)
    return scaled * (before / after.clamp_min(1e-12)).sqrt()


ANVIL_MAPS = (
    (3.923798038567, -6.095026865488, 3.905234618423),
    (3.278126713798, -3.328923386476, 0.989127286973),
    (3.505298394150, -5.137358782410, 1.968325560615),
    (2.815058591845, -3.685181239622, 1.417196497642),
    (2.245503932403, -2.443826979899, 0.963091710461),
    (2.256537145403, -2.166840097229, 0.929501253245),
)


def rail_beta(step, total_steps):
    if step < 240:
        return 0.85 + (step / 240) * 0.08
    if step > total_steps - 50:
        return 0.93 - ((step - (total_steps - 50)) / 50) * 0.08
    return 0.93


def twin_rail_direction(gradients, velocity, step, total_steps):
    """Update the two FP32 EMA rails, using zero-based optimizer step indices."""
    gradients = gradients.float()
    momentum = rail_beta(step, total_steps)
    fast_beta, fast_weight = (0.85, 0.4385) if step >= 514 else (momentum, 1.0)
    velocity[0].lerp_(gradients, 1 - fast_beta)
    velocity[1].lerp_(gradients, 0.02)
    blend = fast_weight * velocity[0] + (1 - fast_weight) * velocity[1]
    return gradients.lerp(blend, momentum)


def anvil_polar_batch(direction):
    """Six BF16 quintic maps with the upstream Gram-trace normalization."""
    rows, cols = direction.shape[-2:]
    transpose = rows > cols
    x = direction.bfloat16()
    if transpose:
        x = x.mT
    x = x.contiguous()
    gram = x @ x.mT
    trace = gram.diagonal(dim1=-2, dim2=-1).float().sum(-1)[..., None, None]
    scale = trace.sqrt() * 1.05 + 1e-6
    x = (x.float() / scale).bfloat16()
    gram = (gram.float() / scale.square()).bfloat16()
    for index, (a, b, c) in enumerate(ANVIL_MAPS):
        if index:
            gram = x @ x.mT
        poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        if rows > 1024:
            x = (poly @ x).add_(x, alpha=a)
        else:
            x = torch.baddbmm(x, poly, x, beta=a)
    return x.mT if transpose else x


def normalize_anvil_lanes(update, second_moment):
    """Use the same lane orientation and Frobenius compensation as upstream."""
    rows, cols = update.shape[-2:]
    red_dim = -1 if rows >= cols else -2
    power = update.float().square().mean(dim=red_dim, keepdim=True)
    lane_length = update.size(red_dim)
    before = (power.sum(dim=(-2, -1), keepdim=True) * lane_length).sqrt()
    second_moment.lerp_(power, 0.1)
    gain = second_moment.clamp_min(1e-10).rsqrt()
    after = ((power * lane_length) * gain.square()).sum(dim=(-2, -1), keepdim=True).sqrt()
    return update * (gain * (before / after.clamp_min(1e-10))).to(update.dtype)


class MatrixMomentum:
    def __init__(self, parameters, momentum=0.95, *, normalize_rows=False, anvil=False, total_steps=None):
        if anvil and (total_steps is None or total_steps < 1):
            raise ValueError("The ANVIL matrix schedule requires the planned number of updates")
        by_shape = defaultdict(list)
        for param in parameters:
            by_shape[param.shape].append(param)
        self.world = dist.get_world_size() if dist.is_initialized() else 1
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.momentum = momentum
        self.anvil = anvil
        self.total_steps = total_steps
        self.step_index = 0
        self.groups = []
        offset = 0
        for shape, params in by_shape.items():
            assignments = [[] for _ in range(self.world)]
            for index in range(len(params)):
                assignments[(offset + index) % self.world].append(index)
            offset = (offset + len(params)) % self.world
            slots = max(map(len, assignments))
            local = assignments[self.rank]
            velocity_shape = (len(local), *shape)
            if anvil:
                velocity = params[0].new_zeros((2, *velocity_shape), dtype=torch.float32)
            else:
                velocity = params[0].new_zeros(velocity_shape)
            send = params[0].new_zeros((slots, *shape), dtype=torch.bfloat16)
            receive = params[0].new_empty((self.world * slots, *shape), dtype=torch.bfloat16)
            power = None
            if anvil:
                lane_shape = (shape[0], 1) if shape[0] >= shape[1] else (1, shape[1])
                power = velocity.new_zeros((len(local), *lane_shape), dtype=torch.float32)
            elif normalize_rows:
                power = velocity.new_zeros((len(local), shape[0], 1), dtype=torch.float32)
            self.groups.append((params, assignments, velocity, send, receive, power))

    @torch.no_grad()
    def step(self, lr, decay):
        for params, assignments, velocity, send, receive, power in self.groups:
            local = assignments[self.rank]
            if local:
                grads = torch.stack([params[index].grad for index in local])
                if self.anvil:
                    direction = twin_rail_direction(grads, velocity, self.step_index, self.total_steps)
                    update = normalize_anvil_lanes(anvil_polar_batch(direction), power)
                else:
                    velocity.lerp_(grads, 1-self.momentum)
                    direction = grads.lerp_(velocity, self.momentum)
                    update = polar_batch(direction)
                    if power is not None:
                        update = normalize_neurons(update, power)
                send[:len(local)].copy_(update)
            if self.world > 1:
                dist.all_gather_into_tensor(receive, send)
            else:
                receive.copy_(send)
            slots = send.size(0)
            updates = [None] * len(params)
            for rank, indices in enumerate(assignments):
                for slot, index in enumerate(indices):
                    updates[index] = receive[rank*slots + slot]
            rows, cols = params[0].shape
            scale = math.sqrt(max(1, rows/cols))
            torch._foreach_mul_(params, decay)
            torch._foreach_add_(params, updates, alpha=-lr*scale)
        self.step_index += 1

    def zero_grad(self):
        for params, *_ in self.groups:
            for param in params:
                param.grad = None
