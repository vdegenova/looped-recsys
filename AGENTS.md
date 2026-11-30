# AGENTS.md

Guidance for coding agents (and people) working in this repo. Read README.md first for what the project found.

## What this repo is

A small research codebase: SASRec / HSTU / looped (weight-shared) variants for next-item recommendation, plus the
exact job lists, shipped results and analysis scripts behind the write-up. Plain PyTorch, no framework. The point is
**reproducibility**: anyone should be able to rerun a job line and get the same numbers, or rebuild every table and
figure from `results/runs/` without a GPU.

## If someone just pointed you at this repo

Get them to a working, verified setup first, then explore:

1. `make setup` (needs [uv](https://docs.astral.sh/uv/); install it if missing), then `make test`. Should pass in seconds.
2. `make results`: rebuilds the significance test, `results/tables.md` and `docs/img/results/` from the shipped
   runs. It should print "23 of 27" and leave `git status` clean. If files change, something is off; say so.
3. `make smoke`: a 2-epoch looped model on Amazon Beauty. The first run downloads the dataset (~45 MB); training
   takes about a minute on a laptop GPU (Apple MPS or CUDA), longer on CPU.
   Read `runs/smoke_looped/result.json` with them: `test_NDCG@10_by_loops` is the same weights served at 1–32
   loops, `state_change_by_loop` shows the state settling.
4. Then offer next steps: explain a part of `model.py`, compare two shipped runs, or try one of the open questions
   below. Full training runs want a GPU (30 min to 2 h each); don't launch a whole jobs file on a laptop.

## Commands

```bash
make help                                  # all common tasks
uv sync                                    # install (Python 3.12+, uv); includes analysis + test deps
uv run pytest                              # ~2 s, CPU only; run after any change to src/
uv run python -m lrec.train --help         # all training flags, grouped
experiments/run_jobs.sh experiments/jobs/main.txt 4                 # full replication (GPU)
uv run python analysis/significance.py && uv run python analysis/tables.py && uv run python analysis/figures.py
```

Environment variables: `LREC_DATA` (dataset cache, default `data/`), `LREC_RUNS` (training output, default `runs/`),
`LREC_RESULTS` (what the analysis scripts read, default `results/runs/`).

## Layout

- `src/lrec/model.py`: `SASRec` is the one model class. `arch="hstu"` swaps in `HSTUBlock`. Looping is `loops` x
  `n_layers` blocks. `inject` picks the loop mechanism (`none`, `concat`, `moltkv`), and `readout` picks how loop
  states become the prediction. `build_model(args, n_items)` is the only constructor the scripts use.
- `src/lrec/train.py`: one run per call; writes `result.json` (schema below). `evaluate.py`: per-user ranks from a
  checkpoint.
- `experiments/jobs/*.txt`: `run_name|train.py args`. Run names encode the experiment group (`fin_`, `fix_`,
  `sp_`, `tp_`/`tp2_`, `molt*`, `tune_`/`htune_`, `hval_`) and end in `_s{seed}`. Analysis code looks runs up by
  these names.
- `results/runs/<name>/`: shipped `result.json`, `eval.json`, `ranks.npz`. This is the ground truth for the write-up.
- `analysis/common.py`: paths, seed mean/std helpers, the published semantic-ID numbers (with sources).

## Open questions worth trying

Each is small enough for a few GPU runs. Add a flag (default off), job lines with 3 seeds, and compare to the shipped
baselines with `analysis/significance.py`.

- **The recall gap.** The looped model wins NDCG@10 but trails SASRec-2 on Recall@10 by 3–6%. Checkpoints are chosen
  on validation NDCG@10; does choosing on Recall@10 (or a mix) close the gap?
- **Looped HSTU at a tuned width.** Looped HSTU was only run at the original repo's width (50). HSTU at width 256
  ties SASRec; does looping it help the way it helps SASRec on sparse data?
- **Spend the saved parameters.** 40–90% of parameters sit in the item-embedding table, so looping saves only ~20%.
  ALBERT-style factorized item embeddings could make the looped model genuinely small.
- **Adaptive depth.** The state settles by loop 2–3 for most users. Stop each user's loops once the state stops
  changing (`state_change_by_loop`) and measure the compute saved vs accuracy lost.
- **Other sparse catalogs.** Does the sparse-data win hold on newer or larger Amazon releases, or Yelp?

## Rules that protect the results

1. **Don't change what an existing flag does.** Every shipped result was produced by a specific job line. A new
   behavior gets a new flag whose default is the old behavior.
2. **Keep the RNG consumption order.** Parameter creation order in `SASRec.__init__`, the separate `loop_rng` for
   loop sampling, and `torch.manual_seed(seed)` before data loading all affect results bit for bit. Add new modules
   only under a flag, after the existing ones.
3. **Don't edit `results/runs/` by hand.** Regenerate it from real runs. Never adjust a number to match the write-up.
4. **Select on validation, report test.** Nothing may choose a checkpoint, depth or hyperparameter on test (the
   `--protocol hstu` mode exists only to match the HSTU repo's own numbers and is labeled as such).
5. **Report 3 seeds** (`_s1`, `_s2`, `_s3`) for anything that goes in a table, with sample std.
6. **Full-catalog ranking only.** No sampled negatives.

## result.json schema

`args` (all CLI args), `params`, `best_val_NDCG@10`, `test` (HR/NDCG @5/10/20/50/200, MRR, COV@10),
`test_NDCG@10_by_loops` (same weights served at other loop counts), `state_change_by_loop`, `readout_weights`,
`mem_attention_by_loop` (moltkv only), `minutes`, `history` (per-evaluation loss and validation metrics).
Older shipped files may lack newer `args` keys; `build_model` falls back to defaults for them.

## Adding an experiment

1. Add the mechanism behind a flag in `model.py` / `train.py` (default = off), with a test in `tests/test_model.py`.
   Every variant must pass the causality test: a later item must never change an earlier position's output.
2. Smoke-test it locally for 1–2 epochs, then add job lines (3 seeds) to a jobs file. Use a new run-name prefix.
3. Run on a GPU with `experiments/run_jobs.sh`, then `lrec.evaluate` if you need per-user analysis, then extend
   `analysis/` to read the new prefix.

## Style

- Python 3.12, type hints where they help, docstrings that say *why*. Keep `model.py` readable top to bottom.
- Figures: matplotlib with `analysis/common.style()`, serif fonts, red = looped model, blue/green = item-ID
  baselines, grey = published models. Labels must not overlap lines or other text. Write to `docs/img/`.
- Training runs are heavy. Don't launch full jobs files on a laptop; use a GPU machine.
