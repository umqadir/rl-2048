"""Shared transformer trunk and the two learning-agent heads.

Both learning agents in this study, PPO and afterstate TD, read the board with the
same trunk, so their capacity and inductive biases are identical and the algorithm is
the only thing that differs between them. The trunk tokenizes the sixteen cells of a
4x4 board by tile exponent, adds a learned position embedding per cell, runs a stack
of pre-LN transformer encoder blocks, and mean-pools the final residual stream into a
single board vector that the heads read.

The blocks are written by hand rather than with nn.TransformerEncoder so the
interpretability phase has clean access to the residual stream after each layer and to
the per-head attention output. Passing return_intermediates=True to a forward returns
those tensors in a dict alongside the usual output. No symmetry is baked into the
architecture: the study asks whether D4 equivariance emerges, so it must not be
assumed here.

No dropout (the model is small and trained by reinforcement learning), float32
throughout, and it runs on CUDA, MPS or CPU, whichever get_device finds.
"""

import os

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

# Finite stand-in for negative infinity when masking illegal action logits. Using a
# real -inf would make masked-out entries NaN once they pass through log_softmax and
# an entropy sum, so a large negative number is used instead.
NEG_INF = -1e9


def get_device():
    """CUDA when available, then MPS, then CPU. The code stays float32 on all three.

    The main training runs happen on a rented Linux GPU box while development and the
    interpretability work happen on an Apple laptop, so the same code has to pick a
    sensible device in both places. Nothing else in the codebase branches on the device.
    The RL2048_DEVICE environment variable overrides the choice, which is what the
    throughput comparison between devices uses.
    """
    override = os.environ.get("RL2048_DEVICE")
    if override:
        return torch.device(override)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class TrunkConfig:
    """Shape of the shared trunk. The two agents build it with identical values."""

    vocab_size: int = 16   # tile exponents 0..15
    n_positions: int = 16  # the sixteen board cells
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    mlp_hidden: int = 512   # four times d_model


class TransformerBlock(nn.Module):
    """One pre-LN transformer encoder block over the sixteen cell tokens.

    Layout is the standard pre-norm residual pair: x = x + Attn(LN(x)) followed by
    x = x + MLP(LN(x)). Multi-head self-attention is unmasked (every cell may attend
    to every cell) and uses scaled dot-product attention. When need_head_out is set the
    forward also returns the per-head attention output of shape (B, n_heads, T,
    head_dim), the natural surface for later head-level interpretability, taken before
    the heads are concatenated and projected.
    """

    def __init__(self, d_model, n_heads, mlp_hidden):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, mlp_hidden)
        self.fc2 = nn.Linear(mlp_hidden, d_model)

    def forward(self, x, need_head_out=False):
        b, t, c = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(b, t, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = F.scaled_dot_product_attention(q, k, v)  # (b, n_heads, t, head_dim)
        head_out = attn if need_head_out else None
        merged = attn.transpose(1, 2).reshape(b, t, c)
        x = x + self.proj(merged)
        h2 = self.ln2(x)
        x = x + self.fc2(F.gelu(self.fc1(h2)))
        return x, head_out


class Trunk(nn.Module):
    """Token and position embeddings plus the stack of transformer blocks.

    forward accepts a batch of boards shaped (B, 4, 4) or (B, 16) of any integer dtype
    holding tile exponents. It returns the mean-pooled board vector of shape
    (B, d_model). With return_intermediates=True it also returns a dict holding the
    residual stream after each layer, the per-head attention output of each layer, the
    final normalized residual stream, and the pooled vector, for the interpretability
    phase.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = nn.Parameter(torch.zeros(config.n_positions, config.d_model))
        self.blocks = nn.ModuleList(
            [TransformerBlock(config.d_model, config.n_heads, config.mlp_hidden)
             for _ in range(config.n_layers)]
        )
        self.ln_f = nn.LayerNorm(config.d_model)
        nn.init.normal_(self.token_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb, std=0.02)

    def forward(self, boards, return_intermediates=False):
        tokens = boards.reshape(boards.shape[0], self.config.n_positions).long()
        x = self.token_emb(tokens) + self.pos_emb
        residual_streams = []
        attention_per_head = []
        for block in self.blocks:
            x, head_out = block(x, need_head_out=return_intermediates)
            if return_intermediates:
                residual_streams.append(x)
                attention_per_head.append(head_out)
        x = self.ln_f(x)
        pooled = x.mean(dim=1)
        if return_intermediates:
            intermediates = {
                "residual_streams": residual_streams,
                "attention_per_head": attention_per_head,
                "final_residual": x,
                "pooled": pooled,
            }
            return pooled, intermediates
        return pooled


class PolicyValueHead(nn.Module):
    """PPO head: four action logits and a scalar state value from the pooled vector.

    The policy layer is initialized small so the untrained policy is close to uniform,
    which keeps early PPO updates stable.
    """

    def __init__(self, d_model, n_actions=4):
        super().__init__()
        self.policy = nn.Linear(d_model, n_actions)
        self.value = nn.Linear(d_model, 1)
        nn.init.orthogonal_(self.policy.weight, gain=0.01)
        nn.init.zeros_(self.policy.bias)
        nn.init.orthogonal_(self.value.weight, gain=1.0)
        nn.init.zeros_(self.value.bias)

    def forward(self, pooled):
        return self.policy(pooled), self.value(pooled).squeeze(-1)


class ValueHead(nn.Module):
    """Afterstate TD head: a single scalar value from the pooled vector."""

    def __init__(self, d_model):
        super().__init__()
        self.value = nn.Linear(d_model, 1)

    def forward(self, pooled):
        return self.value(pooled).squeeze(-1)


class PolicyValueNet(nn.Module):
    """Trunk plus policy-value head, used by PPO.

    forward returns (logits, value) of shapes (B, 4) and (B,). With
    return_intermediates=True it returns (logits, value, intermediates).
    """

    def __init__(self, config=None):
        super().__init__()
        self.config = config or TrunkConfig()
        self.trunk = Trunk(self.config)
        self.head = PolicyValueHead(self.config.d_model)

    def forward(self, boards, return_intermediates=False):
        if return_intermediates:
            pooled, intermediates = self.trunk(boards, return_intermediates=True)
            logits, value = self.head(pooled)
            return logits, value, intermediates
        pooled = self.trunk(boards)
        return self.head(pooled)


class SplitPolicyValueNet(nn.Module):
    """PPO network with separate policy and value trunks of the same shape.

    Same interface as PolicyValueNet: forward returns (logits, value), and with
    return_intermediates=True also the policy trunk's intermediates. The value loss
    therefore never reaches the trunk the policy reads. self.trunk is the policy trunk,
    so code that addresses net.trunk sees the network that chooses actions.
    """

    def __init__(self, config=None):
        super().__init__()
        self.config = config or TrunkConfig()
        self.trunk = Trunk(self.config)
        self.value_trunk = Trunk(self.config)
        self.head = PolicyValueHead(self.config.d_model)

    def policy_parameters(self):
        return list(self.trunk.parameters()) + list(self.head.policy.parameters())

    def value_parameters(self):
        return list(self.value_trunk.parameters()) + list(self.head.value.parameters())

    def forward(self, boards, return_intermediates=False):
        if return_intermediates:
            pooled, intermediates = self.trunk(boards, return_intermediates=True)
        else:
            pooled = self.trunk(boards)
        logits = self.head.policy(pooled)
        value = self.head.value(self.value_trunk(boards)).squeeze(-1)
        if return_intermediates:
            return logits, value, intermediates
        return logits, value


class RunningMeanStd(nn.Module):
    """Running mean and variance of a scalar stream, merged batch by batch.

    Held as buffers so the statistics travel in the model's state_dict and survive a
    checkpoint and resume. Used by PPO's optional value normalization: the value head
    predicts (return - mean) / std.
    """

    def __init__(self, eps=1e-4):
        super().__init__()
        self.register_buffer("mean", torch.zeros(()))
        self.register_buffer("var", torch.ones(()))
        self.register_buffer("count", torch.tensor(eps))

    @torch.no_grad()
    def update(self, x):
        x = x.reshape(-1).float()
        batch_mean = x.mean()
        batch_var = x.var(unbiased=False)
        batch_count = float(x.numel())
        delta = batch_mean - self.mean
        total = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total
        m2 = self.var * self.count + batch_var * batch_count + delta ** 2 * self.count * batch_count / total
        self.mean.copy_(new_mean)
        self.var.copy_(m2 / total)
        self.count.copy_(total)

    @property
    def std(self):
        return torch.sqrt(self.var + 1e-8)

    def normalize(self, x):
        return (x - self.mean) / self.std

    def denormalize(self, x):
        return x * self.std + self.mean


def build_ppo_net(trunk_config=None, shared_trunk=True, value_norm=False):
    """The PPO network a config asks for.

    shared_trunk=True and value_norm=False give a plain PolicyValueNet, whose state_dict
    is the one every committed PPO checkpoint holds. value_norm attaches a RunningMeanStd
    as net.return_rms.
    """
    net = (PolicyValueNet if shared_trunk else SplitPolicyValueNet)(trunk_config)
    if value_norm:
        net.return_rms = RunningMeanStd()
    return net


def build_ppo_net_from_config(config_dict):
    """build_ppo_net from a saved training config; configs predating the options load as
    the shared-trunk network without value normalization."""
    return build_ppo_net(TrunkConfig(**config_dict["trunk"]),
                         shared_trunk=config_dict.get("shared_trunk", True),
                         value_norm=config_dict.get("value_norm", False))


class ValueNet(nn.Module):
    """Trunk plus value head, used by afterstate TD.

    forward returns the scalar value of shape (B,). With return_intermediates=True it
    returns (value, intermediates).
    """

    def __init__(self, config=None):
        super().__init__()
        self.config = config or TrunkConfig()
        self.trunk = Trunk(self.config)
        self.head = ValueHead(self.config.d_model)

    def forward(self, boards, return_intermediates=False):
        if return_intermediates:
            pooled, intermediates = self.trunk(boards, return_intermediates=True)
            return self.head(pooled), intermediates
        pooled = self.trunk(boards)
        return self.head(pooled)


def count_params(module):
    """Total number of parameters in a module."""
    return sum(p.numel() for p in module.parameters())
