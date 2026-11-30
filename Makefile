# Common tasks. `make help` lists them. Everything runs through uv (https://docs.astral.sh/uv/).
.PHONY: help setup test smoke results diagrams train-sasrec train-looped reproduce

COMMON = --dataset beauty --max-len 50 --d 256 --heads 2 --dropout 0.5
LOOPED = --n-layers 1 --loops 4 --train-loops poisson:4 --loop-cap 8 --inject concat --readout attn-final --carry-norm rms

help:  ## list targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-14s %s\n", $$1, $$2}'

setup:  ## install Python deps (incl. analysis + test groups)
	uv sync

test:  ## fast CPU checks of every model variant (~2 s)
	uv run pytest -q

smoke:  ## 2-epoch looped model on Amazon Beauty (downloads data; a few minutes on CPU/MPS)
	uv run python -m lrec.train --name smoke_looped $(COMMON) $(LOOPED) --epochs 2 --eval-every 1

results:  ## rebuild significance tests, tables and figures from the shipped results (no GPU)
	uv run python analysis/significance.py
	uv run python analysis/tables.py > /dev/null
	uv run python analysis/figures.py

diagrams:  ## redraw the architecture diagrams
	uv run python analysis/diagrams/explainers.py
	uv run python analysis/diagrams/carry_norm.py

train-sasrec:  ## full 2-layer SASRec on Beauty (GPU recommended)
	uv run python -m lrec.train --name beauty_sas2 $(COMMON) --n-layers 2

train-looped:  ## full final looped model on Beauty (GPU recommended)
	uv run python -m lrec.train --name beauty_looped $(COMMON) $(LOOPED)

JOBS ?= experiments/jobs/main.txt
P ?= 4
reproduce:  ## run a whole jobs file on a GPU: make reproduce JOBS=experiments/jobs/main.txt P=4
	experiments/run_jobs.sh $(JOBS) $(P)
