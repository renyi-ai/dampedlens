"""The project-specific processing: damped blocks, as in the dlens experiments (experiments/ca_damping.py, RowDamping
with part "block", and its presence penalty).

Damped lens: block i in [start, end] (inclusive) computes  x <- x + s (block(x) - x)  instead of  x <- block(x),  x its
input, at every token position (prompt and reply; the caches fill with damped states). s = 1 is the original model,
s = 0 skips the blocks. Fine damped lens: the same with a coefficient s_i per block. The coefficients are per batch row,
so the damped and the original reply come from one batched generate call."""

import torch
from transformers import LogitsProcessor


class Damping:
    """Forward hooks on every block, registered once. set(w) before a forward, w [n_blocks, B] fp32 on the model's
    device (w[i, r] = s where block i is damped in row r, else 1); set(None) after. torch.lerp in fp32 with one bf16
    rounding; a block whose rows are all 1 is left untouched."""

    def __init__(self, blocks):
        self.w = [None] * len(blocks)
        for i, block in enumerate(blocks):
            block.register_forward_hook(self.hook(i), prepend=True)

    def set(self, w):
        self.w = [None if w is None or bool((w[i] == 1).all()) else w[i][:, None, None] for i in range(len(self.w))]

    def hook(self, i):
        def f(block, args, y):  # args[0]: the block input
            if self.w[i] is not None:
                return torch.lerp(args[0].float(), y.float(), self.w[i]).to(y.dtype)
        return f


def weights(n_blocks, rows):
    """rows: per batch row the damped lens (start, end, s), the fine damped lens (a list of n_blocks coefficients) or
    None (the original model) -> w [n_blocks, B] fp32."""
    w = torch.ones(n_blocks, len(rows), dtype=torch.float32)
    for j, r in enumerate(rows):
        if isinstance(r, list):
            w[:, j] = torch.tensor(r, dtype=torch.float32)
        elif r is not None:
            w[r[0]:r[1] + 1, j] = r[2]
    return w


class Presence(LogitsProcessor):
    """Presence penalty (OpenAI / vLLM): minus `penalty` on every token generated so far (the ids after the P prompt
    positions). generate applies it before its temperature / top-k / top-p warpers, as vLLM does."""

    def __init__(self, P, penalty):
        self.P, self.penalty = P, penalty

    def __call__(self, ids, scores):
        seen = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, ids[:, self.P:].to(scores.device), True)
        return scores - self.penalty * seen.to(scores.dtype)
