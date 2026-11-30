"""Datasets: MovieLens-1M and the Amazon 2014 5-core Beauty / Sports / Toys benchmarks (downloaded on first use).

Preprocessing (as in HSTU and TIGER):
- every rating / review counts as an interaction (no rating threshold)
- each user's history is sorted by timestamp
- leave-one-out: last item = test, second-to-last = validation
- item ids are remapped to 1..N (0 is padding)
"""

from __future__ import annotations

import io
import os
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

ML1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
DATA_DIR = Path(os.environ.get("LREC_DATA", Path(__file__).resolve().parents[2] / "data"))


def download_ml1m(data_dir: Path = DATA_DIR) -> Path:
    path = data_dir / "ml-1m" / "ratings.dat"
    if path.exists():
        return path
    data_dir.mkdir(parents=True, exist_ok=True)
    print(f"downloading {ML1M_URL}")
    with urllib.request.urlopen(ML1M_URL) as r:
        raw = r.read()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        z.extract("ml-1m/ratings.dat", data_dir)
    return path


@dataclass
class SeqData:
    seqs: list[np.ndarray]  # per-user full history (remapped item ids)
    n_items: int
    times: list[np.ndarray] | None = None  # per-user timestamps (seconds), aligned with seqs

    @property
    def n_users(self) -> int:
        return len(self.seqs)


def load_ml1m() -> SeqData:
    path = download_ml1m()
    lines = path.read_text(encoding="latin-1").split()
    arr = np.array([ln.split("::") for ln in lines], dtype=np.int64)[:, [0, 1, 3]]
    users, items, ts = arr[:, 0], arr[:, 1], arr[:, 2]
    uniq_items, item_idx = np.unique(items, return_inverse=True)
    item_ids = item_idx + 1  # 0 = pad
    order = np.lexsort((ts, users))  # sort by user, then time (stable)
    users, item_ids, ts = users[order], item_ids[order], ts[order]
    bounds = np.flatnonzero(np.diff(users)) + 1
    seqs = np.split(item_ids, bounds)
    return SeqData(seqs=seqs, n_items=len(uniq_items), times=np.split(ts, bounds))


AMAZON = {  # TIGER's three Amazon 2014 5-core benchmarks: (folder, file stem)
    "beauty": ("amazon-beauty", "Beauty"),
    "sports": ("amazon-sports", "Sports_and_Outdoors"),
    "toys": ("amazon-toys", "Toys_and_Games"),
}
AMAZON_URL = "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/"


def load_amazon(name: str, data_dir: Path = DATA_DIR) -> SeqData:
    """Amazon 2014 5-core category. Each review = one interaction, sorted by unixReviewTime per user
    (stable on file order). Item ids are assigned in sorted-ASIN order (see item_asins)."""
    import gzip
    import json as _json

    folder, stem = AMAZON[name]
    path = data_dir / folder / f"reviews_{stem}_5.json.gz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {AMAZON_URL}reviews_{stem}_5.json.gz")
        urllib.request.urlretrieve(f"{AMAZON_URL}reviews_{stem}_5.json.gz", path)
    rows = []
    with gzip.open(path, "rt") as f:
        for i, line in enumerate(f):
            r = _json.loads(line)
            rows.append((r["reviewerID"], r["asin"], int(r["unixReviewTime"]), i))
    users = {u: k for k, u in enumerate(sorted({r[0] for r in rows}))}
    items = {a: k + 1 for k, a in enumerate(sorted({r[1] for r in rows}))}
    by_user: dict[int, list] = {}
    for u, a, t, i in rows:
        by_user.setdefault(users[u], []).append((t, i, items[a]))
    srt = [sorted(v) for _, v in sorted(by_user.items())]
    seqs = [np.array([x[2] for x in v], dtype=np.int64) for v in srt]
    times = [np.array([x[0] for x in v], dtype=np.int64) for v in srt]
    return SeqData(seqs=seqs, n_items=len(items), times=times)


def load_dataset(name: str) -> SeqData:
    """name in {"ml1m", "beauty", "sports", "toys"}."""
    return load_ml1m() if name == "ml1m" else load_amazon(name)


def _left_pad(seq: np.ndarray, max_len: int) -> np.ndarray:
    out = np.zeros(max_len, dtype=np.int64)
    s = seq[-max_len:]
    out[max_len - len(s):] = s
    return out


def train_tensors(data: SeqData, max_len: int, holdout: int = 2, windows: bool = False, with_time: bool = False):
    """Next-item training on history[:-holdout]. holdout=2 (val+test, ours) or 1 (HSTU repo).

    windows=True: cut each training history into consecutive chunks of max_len+1 (from the end), so a short
    context still uses every interaction as a target (default keeps only the last max_len targets per user).
    """
    xs, ys, ts = [], [], []
    for u, s in enumerate(data.seqs):
        tr = s[:-holdout]
        ends = range(len(tr), 1, -max_len) if windows else [len(tr)]
        for end in ends:
            w = tr[max(0, end - max_len - 1):end]
            xs.append(_left_pad(w[:-1], max_len))
            ys.append(_left_pad(w[1:], max_len))
            if with_time:
                ts.append(_left_pad(data.times[u][:-holdout][max(0, end - max_len - 1):end][:-1], max_len))
    out = (torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys)))
    return out + (torch.from_numpy(np.stack(ts)),) if with_time else out


def eval_tensors(data: SeqData, max_len: int, split: str, with_time: bool = False):
    """Context and single target per user. split in {'val', 'test'}. with_time adds context timestamps."""
    cut = 2 if split == "val" else 1
    xs, ys, ts = [], [], []
    for u, s in enumerate(data.seqs):
        xs.append(_left_pad(s[:-cut], max_len))
        ys.append(s[-cut])
        if with_time:
            ts.append(_left_pad(data.times[u][:-cut], max_len))
    out = (torch.from_numpy(np.stack(xs)), torch.tensor(ys))
    return out + (torch.from_numpy(np.stack(ts)),) if with_time else out
