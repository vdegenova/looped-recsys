# looped-recsys

**Looped transformers for sequential recommendation.** Instead of stacking N distinct transformer layers, a looped
model runs *one* shared layer N times. This repo builds a looped version of SASRec and evaluates it against tuned
SASRec, tuned HSTU and five published semantic-ID models on the standard Amazon and MovieLens benchmarks.

Write-up: *link coming*

## Play with it using your coding agent

Paste this into Claude Code, Codex, Cursor or whatever coding agent you use:

```text
Clone https://github.com/vdegenova/looped-recsys and follow its AGENTS.md. Set it up, run the tests, rebuild
the results from the shipped runs, then train a small looped model for a couple of epochs and walk me through
what the looping does. After that, suggest a few experiments we could try next.
```

The repo is set up for that: [AGENTS.md](AGENTS.md) tells the agent how to work here and what not to break, every
experiment is one line in `experiments/jobs/`, and `make` covers the common tasks. Prefer to drive it yourself?

```bash
make setup test results   # install, run the tests, rebuild every table and figure from results/ (no GPU)
make smoke                # train a looped model for 2 epochs on Amazon Beauty (about a minute)
make help                 # everything else
```

![Test NDCG@10 under TIGER's evaluation setup: published semantic-ID models, tuned SASRec and HSTU, and the looped model](docs/img/results/sota.png)

## Results in brief

- **It holds up against state of the art on sparse data.** On Amazon Beauty, Toys and Sports, one shared SASRec
  layer looped beats a tuned SASRec (1–8 layers), a tuned HSTU and four of five published semantic-ID models on
  NDCG@10. BRIDGE (2026) is ahead on Beauty and Sports and ties on Toys. The gain over the best SASRec is 3–4%,
  significant per user in 23 of 27 seed-paired comparisons.
- **It loses on dense data, and it trades recall for ranking.** On MovieLens-1M it is 6.5% behind an 8-layer
  SASRec. On the sparse datasets its Recall@10 is 3–6% *below* SASRec-2: it ranks the right item higher, but lands
  it in the top 10 slightly less often.
- **More loops don't help past two.** Accuracy peaks at 2 loops whatever the loop mechanism, including a MoLT-style
  variant that attends over every earlier loop. The gain comes from sharing weights on sparse data, not from depth.

Full tables with error bars and significance marks: [results/tables.md](results/tables.md).

## The model

![Depth vs loops: same compute, different weights](docs/img/diagrams/depth_vs_loops.png)

The final model (`--inject concat --carry-norm rms --readout attn-final`) loops one SASRec block. Three things make
it work at any serving depth:

1. **Random depth in training.** Each batch samples its loop count from a log-normal Poisson (mean 4, capped at 8),
   following [Geiping et al. 2025](https://arxiv.org/abs/2502.05171).
2. **Input re-injection.** Every loop after the first sees `Linear([state ; e])`, where `e` is the original item +
   position embedding.
3. **Carry-norm.** The carried state is RMS-normalized before re-injection. Without it the state grows every loop
   and the readout learns to read ~95% from loop 2.

The prediction reads a weighted mix of every loop's state, with the weights chosen by the final state.

<p align="center"><img src="docs/img/diagrams/carry_norm.png" width="440" alt="Carry-norm looped SASRec architecture"></p>

## Main results

Test set, mean ± std over 3 seeds; history ≤ 50 (Amazon) / 200 (MovieLens); last item held out, ranked against the
full catalog; checkpoint chosen on validation. **Bold** = best, _italic_ = second. Marks: looped model significantly
better (per-user paired bootstrap, 95%) in 3 † / 2 ‡ / 1 ° of 3 seeds.

| Model | Beauty NDCG@10 | Beauty R@10 | Toys NDCG@10 | Toys R@10 | Sports NDCG@10 | Sports R@10 | MovieLens-1M NDCG@10 | MovieLens-1M R@10 |
|---|---|---|---|---|---|---|---|---|
| SASRec, 1 layer | 0.0472 ±0.0003 | 0.0825 ±0.0002 | – | – | – | – | 0.1748 ±0.0010 | 0.3002 ±0.0026 |
| SASRec, 2 layers | 0.0487 ±0.0001† | **0.0855** ±0.0008 | 0.0555 ±0.0004† | **0.0938** ±0.0002 | 0.0263 ±0.0001† | **0.0506** ±0.0005 | 0.1837 ±0.0008 | 0.3185 ±0.0022 |
| SASRec, 4 layers | 0.0491 ±0.0005‡ | _0.0844_ ±0.0003 | 0.0548 ±0.0006† | _0.0909_ ±0.0008 | _0.0267_ ±0.0001° | _0.0501_ ±0.0007 | _0.1887_ ±0.0017 | _0.3244_ ±0.0035 |
| SASRec, 8 layers | 0.0483 ±0.0001† | 0.0829 ±0.0010 | – | – | – | – | **0.1944** ±0.0024 | **0.3321** ±0.0023 |
| HSTU, 4 layers (width 256) | _0.0492_ ±0.0007 | 0.0834 ±0.0012 | _0.0556_ ±0.0006‡ | 0.0898 ±0.0017 | 0.0259 ±0.0002† | 0.0460 ±0.0002 | – | – |
| HSTU, 8 layers (repo width 50) | 0.0425 ±0.0014 | 0.0750 ±0.0022 | – | – | – | – | 0.1853 ±0.0014 | 0.3233 ±0.0050 |
| **Looped SASRec, 1 shared layer** | **0.0507** ±0.0004 | 0.0830 ±0.0013 | **0.0576** ±0.0005 | 0.0900 ±0.0015 | **0.0277** ±0.0000 | 0.0476 ±0.0002 | 0.1817 ±0.0029 | 0.3099 ±0.0024 |

<table>
<tr>
<td width="50%"><img src="docs/img/results/vs_sasrec.png" alt="Looped model and HSTU relative to the best SASRec"><br><sub><b>Relative to the best SASRec at any depth.</b> Ahead on all three sparse datasets in every seed; behind on dense MovieLens.</sub></td>
<td width="50%"><img src="docs/img/results/loops.png" alt="Accuracy by serving loop count"><br><sub><b>Accuracy by loops at serving time.</b> Every loop mechanism peaks by loop 2; with carry-norm the state settles instead of growing.</sub></td>
</tr>
<tr>
<td><img src="docs/img/results/regimes.png" alt="Training fit vs test accuracy"><br><sub><b>Two regimes.</b> On Beauty, deeper models fit better but don't test better, and the looped model sits above the line. On MovieLens, fit and test move together.</sub></td>
<td><img src="docs/img/results/molt.png" alt="MoLT-style loops"><br><sub><b>MoLT-style loops.</b> Half the attention goes to earlier loops by loop 8, yet one loop already scores 0.0495 and four score 0.0499.</sub></td>
</tr>
</table>

## Quickstart

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/). Datasets download on first use into `data/`.

```bash
uv sync
uv run pytest                                   # fast CPU checks of every model variant

# 2-layer SASRec on Amazon Beauty
uv run python -m lrec.train --name beauty_sas2 --dataset beauty --max-len 50 --d 256 --heads 2 --dropout 0.5 \
    --n-layers 2

# the final looped model: 1 shared layer, 4 loops
uv run python -m lrec.train --name beauty_looped --dataset beauty --max-len 50 --d 256 --heads 2 --dropout 0.5 \
    --n-layers 1 --loops 4 --train-loops poisson:4 --loop-cap 8 --inject concat --readout attn-final --carry-norm rms
```

Each run writes `runs/<name>/result.json`: test metrics, NDCG@10 at serving loop counts 1–32 (same weights), how much
the state changes per loop, readout weights and the training curve. Runs use CUDA, then Apple MPS, then CPU.

## Reproducing everything

Every run in the write-up is one line in `experiments/jobs/` (`run_name|train.py arguments`), 3 seeds each:

| Jobs file | What it covers | Runs |
|---|---|---|
| [`main.txt`](experiments/jobs/main.txt) | SASRec and HSTU at 1/2/4/8 layers vs looped models, sparse and dense data; loop-mechanism ablations | 99 |
| [`tiger_protocol.txt`](experiments/jobs/tiger_protocol.txt) | TIGER's setup (history ≤ 20, every window), for the semantic-ID comparison | 36 |
| [`molt.txt`](experiments/jobs/molt.txt) | MoLT-style loops and variants | 15 |
| [`baseline_tuning.txt`](experiments/jobs/baseline_tuning.txt) | width × dropout grids that picked the baseline sizes | 60 |
| [`hstu_repo_check.txt`](experiments/jobs/hstu_repo_check.txt) | HSTU sanity check against the official repo's MovieLens number | 4 |

```bash
experiments/run_jobs.sh experiments/jobs/main.txt 4                    # 4 concurrent runs per GPU; re-run to resume
FILTER='^sp_toys_' experiments/run_jobs.sh experiments/jobs/main.txt 4 # just a subset

uv run python -m lrec.evaluate fix_beauty_cn_s1 fin_beauty_sas2_s1 ... # per-user ranks and segments (from checkpoints)
LREC_RESULTS=runs uv run python analysis/significance.py               # paired bootstrap -> results/significance.json
LREC_RESULTS=runs uv run python analysis/tables.py                     # -> results/tables.md
LREC_RESULTS=runs uv run python analysis/figures.py                    # -> docs/img/results/
```

The full set is about 170 run-hours. I ran it 4–8 runs at a time on single NVIDIA A40s (48 GB), where one run took
between 30 minutes and 2 hours.

**You don't need to retrain to check the numbers.** `results/runs/` holds the `result.json` of every finished run,
plus `eval.json` and per-user `ranks.npz` where the analysis needs them. The analysis scripts read it by default:

```bash
uv run python analysis/significance.py   # "looped model significantly better in 23 of 27 seed-paired comparisons"
uv run python analysis/tables.py
uv run python analysis/figures.py
uv run python analysis/diagrams/explainers.py && uv run python analysis/diagrams/carry_norm.py
```

## Repository layout

```
src/lrec/
  data.py        MovieLens-1M and Amazon 2014 5-core loading, leave-one-out splits, padding and windows
  model.py       SASRec and HSTU blocks, looping, carry-norm, MoLT-style memory attention, readouts
  train.py       training CLI: one run -> runs/<name>/result.json
  evaluate.py    per-user evaluation of saved checkpoints -> eval.json, ranks.npz
experiments/
  jobs/*.txt     every configuration in the write-up, 3 seeds each
  run_jobs.sh    runs a jobs file P at a time, skipping finished runs
analysis/        significance tests, tables, figures, architecture diagrams
results/
  runs/          shipped results of every finished run (no checkpoints)
  partial_logs/  training logs of runs stopped early (MoLT variants, HSTU grid cells)
  tables.md      Tables 1–3
docs/img/        figures and diagrams
tests/           CPU checks: every variant trains and serves, causality, weight sharing
```

## Protocol details

- **Data.** MovieLens-1M (every rating is an interaction) and Amazon 2014 5-core Beauty, Sports and Toys (every
  review is an interaction), as in HSTU and TIGER. Histories are sorted by timestamp.
- **Splits.** Leave-one-out: the last item is test, the second-to-last is validation. The checkpoint with the best
  validation NDCG@10 (evaluated every 5 epochs, patience 20 evaluations, at most 200 epochs) is tested.
- **Scoring.** Full-catalog ranking, no sampled negatives. Already-seen items are masked on MovieLens (it never
  repeats) but not on Amazon (repeat purchases are real targets).
- **Training.** Full-softmax cross-entropy over the catalog with cosine logits (temperature 0.05), AdamW, lr 1e-3,
  batch 128. Widths and dropout come from `baseline_tuning.txt`: d=256 and dropout 0.5 on Amazon, d=128 and dropout
  0.2 on MovieLens, for every SASRec-family model.
- **TIGER's setup** (`--max-len 20 --train-windows`) is used only for Table 1, so the numbers line up with what the
  semantic-ID papers report. Published numbers come from each paper (sources in `analysis/common.py`). They're from
  different codebases, so treat them as reference points, not a head-to-head.
- **HSTU** is a plain-PyTorch port of `SequentialTransductionUnitJagged` from
  [meta-recsys/generative-recommenders](https://github.com/meta-recsys/generative-recommenders), including the
  relative position and time biases. Under that repo's protocol it scores 0.1717 NDCG@10 on MovieLens-1M (repo:
  0.1720; `hstu_repo_check.txt`).

## Caveats

- Models were selected on NDCG@10. The looped model's Recall@10 deficit (3–6% vs SASRec-2 on sparse data) may
  partly reflect that choice.
- SASRec-2 on Toys and Sports hit the 200-epoch limit while still improving slightly.
- Some runs were stopped early once their learning curves tracked or trailed a finished run: MoLT variants
  (`molt_beauty_last`, `molt2_*`, `molt3_*`) and three of the four HSTU width/dropout cells. They have no test
  results; their training logs are in `results/partial_logs/`.

## Related work

- Looping a layer: [Universal Transformers](https://arxiv.org/abs/1807.03819) (2018);
  [recurrent-depth reasoning, Geiping et al.](https://arxiv.org/abs/2502.05171) (2025);
  [Mixture-of-Loops (MoLT)](https://arxiv.org/abs/2611.34923) (2026).
- Sharing weights: [ALBERT](https://arxiv.org/abs/1909.11942) (2019).
- Looping in recommendation: [ReaRec](https://arxiv.org/abs/2503.22675) (2025),
  [LoopRec](https://arxiv.org/abs/2610.30128) (2026), [LoopGR](https://arxiv.org/abs/2610.34157) (2026).
- Baselines: [SASRec](https://arxiv.org/abs/1808.09781) (2018), [HSTU](https://arxiv.org/abs/2402.17152) (2024),
  [TIGER](https://arxiv.org/abs/2305.05065) (2023). On training SASRec properly:
  [Klenitskiy & Vasilev](https://arxiv.org/abs/2309.07602) and [gSASRec](https://arxiv.org/abs/2308.07192) (2023).

## License

MIT. See [LICENSE](LICENSE).
