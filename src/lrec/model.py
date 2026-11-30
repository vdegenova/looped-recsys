"""SASRec / HSTU with an optional looped (weight-shared) depth.

    n_layers=4, loops=1  -> 4 distinct blocks (standard SASRec)
    n_layers=1, loops=4  -> 1 shared block applied 4 times (looped)

Compute per forward pass is n_layers * loops block evaluations in both cases.

Loop mechanisms (``inject``):
    "none"    the state flows straight from one loop into the next.
    "concat"  every loop after the first sees adapter([state ; e]), where e is the input embedding
              (input re-injection, as in Geiping et al. 2025). With carry_norm="rms" the carried state is
              RMS-normalized first. This is the final looped model in the write-up.
    "moltkv"  MoLT-style (arXiv 2611.34923): nothing is carried. Every loop restarts from e and its attention
              also reads the outputs of all earlier loops, at strictly earlier positions, as extra keys/values.

Readout over the loop states h_1..h_R (``readout``):
    "last"        h_R.
    "attn-final"  softmax_r(rmsnorm(h_r) . W h_R / sqrt(d)) mixture; W starts at zero, so it starts as the mean.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    """Pre-LN SASRec block: causal self-attention + feed-forward (no FFN expansion, as in SASRec)."""

    def __init__(self, d: int, n_heads: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d), nn.Dropout(dropout))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, causal: torch.Tensor, pad: torch.Tensor,
                mem: torch.Tensor | None = None, mem_block: torch.Tensor | None = None) -> torch.Tensor:
        h = self.ln1(x)
        if mem is None:
            a, _ = self.attn(h, h, h, attn_mask=causal, need_weights=False)
        else:
            a = self._mem_attn(h, self.ln1(mem), causal, mem_block)
        x = x + self.drop(a)
        x = x + self.ff(self.ln2(x))
        return x * (~pad).unsqueeze(-1)

    def _mem_attn(self, h, hm, causal, mem_block):
        """MoLT-style attention: one softmax over this loop's keys (causal) and memory keys from earlier loops.

        h: (B, L, d) this loop's normalized input. hm: (B, M, d) normalized earlier-loop outputs (M = loops * L).
        causal: (B*H, L, L), True = blocked. mem_block: (B, L, M), True = blocked. Memory keys/values reuse this
        block's own K/V projections. When self._probe is True, records the attention mass on memory (_mem_frac).
        """
        B, L, d = h.shape
        H = self.attn.num_heads
        W, b = self.attn.in_proj_weight, self.attn.in_proj_bias
        q = F.linear(h, W[:d], b[:d])
        k = torch.cat([F.linear(h, W[d:2 * d], b[d:2 * d]), F.linear(hm, W[d:2 * d], b[d:2 * d])], 1)
        v = torch.cat([F.linear(h, W[2 * d:], b[2 * d:]), F.linear(hm, W[2 * d:], b[2 * d:])], 1)
        split = lambda t: t.view(B, t.size(1), H, d // H).transpose(1, 2)  # noqa: E731
        q, k, v = split(q), split(k), split(v)
        blocked = torch.cat([causal.view(B, H, L, L), mem_block.unsqueeze(1).expand(B, H, L, mem_block.size(-1))], -1)
        p = self.attn.dropout if self.training else 0.0
        if getattr(self, "_probe", False):
            w = torch.softmax((q @ k.transpose(-1, -2) / (d // H) ** 0.5).masked_fill(blocked, float("-inf")), -1)
            self._mem_frac = w[..., L:].sum(-1)  # (B, H, L)
            y = w @ v
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=~blocked, dropout_p=p)
        return self.attn.out_proj(y.transpose(1, 2).reshape(B, L, d))


class _BucketGather(torch.autograd.Function):
    """w[idx] with a bincount backward. Plain index backward does millions of atomic adds into a 129-entry table,
    which serializes on GPU (it made HSTU's time bias ~10x slower than the rest of the model)."""

    @staticmethod
    def forward(ctx, w, idx):
        ctx.save_for_backward(idx)
        ctx.n = w.numel()
        return w[idx]

    @staticmethod
    def backward(ctx, go):
        (idx,) = ctx.saved_tensors
        g = torch.bincount(idx.reshape(-1), weights=go.reshape(-1).float(), minlength=ctx.n)
        return g.to(go.dtype), None


class HSTUBlock(nn.Module):
    """HSTU layer (Zhai et al. 2024), following meta-recsys/generative-recommenders' SequentialTransductionUnitJagged.

    x -> LN (no affine) -> SiLU(x W_uvqk) split into u, v, q, k -> A = SiLU(q k^T + rab) / L, causal + pad masked
    (pointwise, no softmax) -> y = u * LN(A v) -> x + W_o dropout(y). rab = relative position bias + bucketed relative
    time bias (bucket = floor(ln(max(|dt|, 1)) / 0.301), 128 buckets). Without timestamps only the position bias is used.
    """

    def __init__(self, d: int, n_heads: int, dropout: float, max_len: int, ctx: dict, num_buckets: int = 128):
        super().__init__()
        self.h, self.dh, self.p, self.max_len, self.nb, self.ctx = n_heads, d // n_heads, dropout, max_len, num_buckets, ctx
        self.uvqk = nn.Parameter(torch.empty(d, 4 * d).normal_(0, 0.02))
        self.o = nn.Linear(d, d)
        nn.init.xavier_uniform_(self.o.weight)
        self.pos_w = nn.Parameter(torch.empty(2 * max_len - 1).normal_(0, 0.02))
        self.ts_w = nn.Parameter(torch.empty(num_buckets + 1).normal_(0, 0.02))

    def forward(self, x: torch.Tensor, causal: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        B, L, d = x.shape
        u, v, q, k = F.silu(F.layer_norm(x, (d,), eps=1e-6) @ self.uvqk).split(d, dim=-1)
        q, k, v = (t.reshape(B, L, self.h, self.dh) for t in (q, k, v))
        att = torch.einsum("bnhd,bmhd->bhnm", q, k)
        i = torch.arange(L, device=x.device)
        bias = self.pos_w[i[None, :] - i[:, None] + self.max_len - 1][None]  # (1, L, L): key j - query i
        bucket = self.ctx.get("bucket")
        if bucket is not None:  # computed once per forward in SASRec.encode, shared by all blocks
            bias = bias + _BucketGather.apply(self.ts_w, bucket)
        att = F.silu(att + bias[:, None]) / L
        allowed = torch.ones(L, L, dtype=torch.bool, device=x.device).tril()[None] & ~pad[:, None, :]
        att = att * allowed[:, None]
        y = torch.einsum("bhnm,bmhd->bnhd", att, v).reshape(B, L, d)
        y = u * F.layer_norm(y, (d,), eps=1e-6)
        x = x + self.o(F.dropout(y, self.p, self.training))
        return x * (~pad).unsqueeze(-1)


class SASRec(nn.Module):
    """Next-item model: item + position embeddings -> n_layers blocks applied `loops` times -> tied-embedding scores.

    arch="hstu" swaps every block for an HSTUBlock (and drops the final LayerNorm, as in the HSTU repo).
    """

    def __init__(
        self,
        n_items: int,
        max_len: int = 200,
        d: int = 50,
        n_heads: int = 1,
        n_layers: int = 2,
        loops: int = 1,
        dropout: float = 0.2,
        temperature: float | None = 0.05,
        inject: str = "none",
        readout: str = "last",
        arch: str = "sasrec",
        carry_norm: str = "none",
        loop_aux: float = 0.0,
        molt_self: bool = False,
        molt_mem: str = "final",
        max_loops: int = 16,
    ):
        super().__init__()
        assert inject in ("none", "concat", "moltkv"), inject
        assert readout in ("last", "attn-final"), readout
        self.n_items, self.max_len, self.loops, self.n_heads = n_items, max_len, loops, n_heads
        self.temperature = temperature  # None -> raw dot product; else cosine / temperature (HSTU repo)
        self.item_emb = nn.Embedding(n_items + 1, d, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, d)
        self.drop = nn.Dropout(dropout)
        self.arch, self._ctx = arch, {}  # _ctx carries HSTU time buckets into the blocks
        self.blocks = nn.ModuleList([
            HSTUBlock(d, n_heads, dropout, max_len, self._ctx) if arch == "hstu" else Block(d, n_heads, dropout)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.Identity() if arch == "hstu" else nn.LayerNorm(d)  # HSTU repo: L2 norm only (in logits)
        self.inject, self.readout = inject, readout
        if inject == "concat":
            self.adapter = nn.Linear(2 * d, d)
        # carry_norm="rms": RMS-normalize the carried state before re-injection. Without it the state grows every
        # loop and the readout learns to lean almost entirely on loop 2.
        # loop_aux > 0: auxiliary next-item loss on every loop's state, so no loop can be ignored.
        self.carry_norm, self.loop_aux = carry_norm, loop_aux
        # moltkv: molt_self lets an item also read its own earlier-loop states (j <= t instead of j < t);
        # molt_mem="layer" makes layer l read what layer l produced in earlier loops (same as "final" for 1 layer).
        # A learned tag per source loop marks which loop a memory key came from (starts at zero).
        self.molt_self, self.molt_mem = molt_self, molt_mem
        if inject == "moltkv":
            self.mem_tag = nn.Parameter(torch.zeros(max_loops, d))
        self._probe = False  # eval only: record the attention mass on earlier-loop memory per loop
        if readout == "attn-final":
            self.ro_proj = nn.Linear(d, d)
            nn.init.zeros_(self.ro_proj.weight)
            nn.init.zeros_(self.ro_proj.bias)
        mask = torch.triu(torch.ones(max_len, max_len, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal", mask, persistent=False)
        nn.init.normal_(self.item_emb.weight, std=d**-0.5)  # unit-scale logits at init
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        with torch.no_grad():
            self.item_emb.weight[0].zero_()

    def encode(self, seq: torch.Tensor, loops: int | None = None, deltas: list | None = None,
               states_out: list | None = None, ts: torch.Tensor | None = None) -> torch.Tensor:
        """seq: (B, L) left-padded item ids -> (B, L, d) hidden states.

        deltas: if a list is passed, appends the per-loop relative state change ||h_r - h_(r-1)|| / ||h_(r-1)||
            at the last position (does the state converge as we loop?).
        states_out: if a list is passed, receives the per-loop states h_1..h_R (before readout / ln_f).
        ts: (B, L) timestamps, used only by HSTU's relative time bias.
        """
        loops = self.loops if loops is None else loops
        self._ctx["bucket"] = None  # HSTU time buckets, [i, j] from t_(i+1) - t_j (the repo's ext_timestamps)
        if ts is not None and self.arch == "hstu":
            ext = torch.cat([ts, ts[:, -1:]], dim=1)
            dt = (ext[:, 1:, None] - ext[:, None, :-1]).abs().clamp(min=1).float()
            self._ctx["bucket"] = (torch.log(dt) / 0.301).long().clamp(0, 128)
        pad = seq == 0
        pos = torch.arange(seq.size(1), device=seq.device)
        x = self.item_emb(seq) * self.item_emb.embedding_dim**0.5 + self.pos_emb(pos)
        x = self.drop(x) * (~pad).unsqueeze(-1)
        L = seq.size(1)
        # block future keys and pad keys; always allow self so no row is fully masked
        eye = torch.eye(L, dtype=torch.bool, device=seq.device)
        mask = (self.causal[:L, :L].unsqueeze(0) | pad.unsqueeze(1)) & ~eye
        mask = mask.repeat_interleave(self.n_heads, dim=0)
        e = x
        states: list = []
        if self.inject == "moltkv":
            x = self._molt_loop(e, mask, pad, loops, deltas, states)
        else:
            for r in range(loops):
                prev = x
                if self.inject == "concat" and r > 0:
                    if self.carry_norm == "rms":
                        x = F.rms_norm(x, (x.size(-1),), eps=1e-5)
                    x = self.adapter(torch.cat([x, e], dim=-1))
                for blk in self.blocks:
                    x = blk(x, mask, pad)
                states.append(x)
                if deltas is not None:
                    a, b = x[:, -1], prev[:, -1]
                    deltas.append(((a - b).norm(dim=-1) / b.norm(dim=-1).clamp(min=1e-6)).mean().item())
        if states_out is not None:
            states_out.extend(states)
        if self.readout != "last":
            x = self._readout(states, pad)
        return self.ln_f(x)

    def _readout(self, states, pad):
        S = torch.stack(states)  # (R, B, L, d)
        k = F.rms_norm(S, (S.size(-1),), eps=1e-5)
        logits = (k * self.ro_proj(states[-1])).sum(-1) / S.size(-1) ** 0.5
        a = torch.softmax(logits, dim=0).unsqueeze(-1)
        # diagnostic: mean readout weight per loop at real positions (is the model using later loops?)
        self._ro_weights = (a.squeeze(-1) * (~pad)).sum((1, 2)).detach() / (~pad).sum().clamp(min=1)
        return (a * S).sum(0) * (~pad).unsqueeze(-1)

    def _molt_loop(self, e, mask, pad, loops, deltas, states):
        B, L, _ = e.shape
        strict = self.causal[:L, :L]  # memory blocked at j > t (molt_self) ...
        if not self.molt_self:
            strict = strict | torch.eye(L, dtype=torch.bool, device=e.device)  # ... or j >= t (default)
        blk1 = strict.unsqueeze(0) | pad.unsqueeze(1)  # (B, L, L)
        prev, self._mem_fracs = e, []
        nb = len(self.blocks)
        mems = [[] for _ in range(nb)]
        for r in range(loops):
            x = e  # restart from the embeddings every loop: only attention memory links the loops
            outs, fr = [], []
            for li, blk in enumerate(self.blocks):
                src = mems[li] if self.molt_mem == "layer" else mems[-1]
                mem = mem_block = None
                if src:
                    mem = torch.cat(src, 1)
                    mem_block = blk1.repeat(1, 1, len(src))
                blk._probe = self._probe if mem is not None else False
                x = blk(x, mask, pad, mem, mem_block)
                outs.append(x)
                if mem is not None and blk._probe:
                    keep = (~pad) & (torch.arange(L, device=e.device) > 0)  # queries that can see any memory
                    fr.append((blk._mem_frac.mean(1) * keep).sum().item() / keep.sum().clamp(min=1).item())
            if fr:
                self._mem_fracs.append(sum(fr) / len(fr))  # mean over layers, per loop
            states.append(x)
            tag = self.mem_tag[min(r, self.mem_tag.size(0) - 1)]
            for li in range(nb):
                mems[li].append(outs[li] + tag)
            if deltas is not None:
                a, b = x[:, -1], prev[:, -1]
                deltas.append(((a - b).norm(dim=-1) / b.norm(dim=-1).clamp(min=1e-6)).mean().item())
            prev = x
        return x

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        """Score hidden states against every item (tied embeddings). Column j -> item id j+1."""
        w = self.item_emb.weight[1:]
        if self.temperature is None:
            return h @ w.T
        h = F.normalize(h, dim=-1, eps=1e-6)
        w = F.normalize(w, dim=-1, eps=1e-6)
        return (h @ w.T) / self.temperature

    def loss(self, seq: torch.Tensor, tgt: torch.Tensor, loops: int | None = None,
             ts: torch.Tensor | None = None) -> torch.Tensor:
        """Full-softmax next-item cross-entropy over all non-pad positions."""
        states = [] if self.loop_aux > 0 else None
        h = self.encode(seq, loops=loops, ts=ts, states_out=states)
        valid = tgt != 0
        loss = F.cross_entropy(self.logits(h[valid]), tgt[valid] - 1)
        if states and len(states) > 1:  # every loop's own state must predict the next item
            aux = sum(F.cross_entropy(self.logits(self.ln_f(s)[valid]), tgt[valid] - 1) for s in states) / len(states)
            loss = loss + self.loop_aux * aux
        return loss


def build_model(a, n_items: int) -> SASRec:
    """Construct the model from parsed train.py arguments (an argparse.Namespace or result.json["args"])."""
    g = lambda k, dflt: getattr(a, k, dflt)  # noqa: E731  (older result.json files lack newer keys)
    return SASRec(n_items, a.max_len, a.d, a.heads, a.n_layers, a.loops, a.dropout,
                  a.temperature if a.temperature > 0 else None, inject=a.inject, readout=a.readout,
                  arch=g("arch", "sasrec"), carry_norm=g("carry_norm", "none"), loop_aux=g("loop_aux", 0.0),
                  molt_self=g("molt_self", False), molt_mem=g("molt_mem", "final"))
