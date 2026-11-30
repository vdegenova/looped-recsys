"""Fast CPU checks on random data: every model variant used in the write-up builds, trains a step and serves at any
loop count. Run with: uv run --group dev pytest"""

from argparse import Namespace

import pytest
import torch

from lrec.model import SASRec, build_model
from lrec.train import parse_args

N_ITEMS, L, B = 50, 12, 6

VARIANTS = {
    "sasrec_2_layers": dict(n_layers=2, loops=1),
    "looped_carry_norm": dict(n_layers=1, loops=4, inject="concat", readout="attn-final", carry_norm="rms"),
    "looped_carry_norm_aux": dict(n_layers=1, loops=4, inject="concat", readout="attn-final", carry_norm="rms",
                                  loop_aux=0.3),
    "looped_last_readout": dict(n_layers=1, loops=4, inject="concat", readout="last"),
    "molt": dict(n_layers=1, loops=4, inject="moltkv", readout="attn-final"),
    "molt_self_layer_mem": dict(n_layers=2, loops=2, inject="moltkv", readout="attn-final", molt_self=True,
                                molt_mem="layer"),
    "hstu_4_layers": dict(n_layers=4, loops=1, arch="hstu"),
}


def batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    seq = torch.randint(1, N_ITEMS + 1, (B, L), generator=g)
    seq[: B // 2, : L // 2] = 0  # left padding
    tgt = torch.randint(1, N_ITEMS + 1, (B, L), generator=g)
    tgt[seq == 0] = 0
    ts = torch.cumsum(torch.randint(1, 10**5, (B, L), generator=g), 1)
    return seq, tgt, ts


@pytest.mark.parametrize("name", VARIANTS)
def test_train_step_and_serve_any_depth(name):
    torch.manual_seed(0)
    m = SASRec(N_ITEMS, L, d=16, n_heads=2, dropout=0.1, **VARIANTS[name])
    seq, tgt, ts = batch()
    loss = m.loss(seq, tgt, loops=3, ts=ts)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())
    m.eval()
    with torch.no_grad():
        for loops in (1, 2, 8):
            h = m.encode(seq, loops=loops, ts=ts)
            assert h.shape == (B, L, 16) and torch.isfinite(h).all()
            assert m.logits(h[:, -1]).shape == (B, N_ITEMS)


def test_looping_shares_weights():
    deep = SASRec(N_ITEMS, L, d=16, n_layers=4, loops=1)
    looped = SASRec(N_ITEMS, L, d=16, n_layers=1, loops=4)
    n = lambda m: sum(p.numel() for p in m.blocks.parameters())  # noqa: E731
    assert n(deep) == 4 * n(looped)


@pytest.mark.parametrize("name", VARIANTS)
def test_causal_no_future_leak(name):
    """Changing the last item must not change any earlier position's output, at any loop count."""
    torch.manual_seed(0)
    m = SASRec(N_ITEMS, L, d=16, n_heads=2, **VARIANTS[name]).eval()
    seq, _, ts = batch()
    seq2 = seq.clone()
    seq2[:, -1] = seq[:, -1] % N_ITEMS + 1
    with torch.no_grad():
        for loops in (1, 3):
            a, b = m.encode(seq, loops=loops, ts=ts), m.encode(seq2, loops=loops, ts=ts)
            assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-6)
            assert not torch.allclose(a[:, -1], b[:, -1])


def test_molt_records_memory_attention():
    m = SASRec(N_ITEMS, L, d=16, n_heads=2, **VARIANTS["molt"]).eval()
    m._probe = True
    with torch.no_grad():
        m.encode(batch()[0], loops=4)
    assert len(m._mem_fracs) == 3 and all(0 <= f <= 1 for f in m._mem_fracs)  # loop 1 has no memory


def test_build_model_from_cli_args():
    a = parse_args(["--dataset", "beauty", "--max-len", "50", "--d", "32", "--heads", "2", "--n-layers", "1",
                    "--loops", "4", "--train-loops", "poisson:4", "--loop-cap", "8", "--inject", "concat",
                    "--readout", "attn-final", "--carry-norm", "rms"])
    m = build_model(a, N_ITEMS)
    assert m.loops == 4 and m.carry_norm == "rms" and hasattr(m, "adapter")
    # older result.json files lack the newer keys: build_model falls back to defaults
    legacy = Namespace(**{k: v for k, v in vars(a).items() if k not in ("carry_norm", "molt_self", "molt_mem")})
    assert build_model(legacy, N_ITEMS).carry_norm == "none"
