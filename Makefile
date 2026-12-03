PY ?= python

.PHONY: all data snapshot analysis crosscheck figures report test lint verify clean-results replicate rerun

all: verify analysis crosscheck figures

data:            ## re-fetch per-item scores from Hugging Face (about 1 hour)
	$(PY) pipeline/fetch_oll_v1.py

snapshot:        ## parity gate + item alignment -> data/snapshot/
	$(PY) pipeline/build_matrices.py

verify:          ## check snapshot hashes against data/snapshot/manifest.json
	$(PY) pipeline/verify_snapshot.py

verify-refetch:  ## also re-download 5% of models and compare content hashes
	$(PY) pipeline/verify_snapshot.py --refetch 0.05

analysis:        ## pre-registered analyses P1-P7 -> results/
	$(PY) pipeline/analyze.py

replicate:       ## compare with Kotawala / Kankaras / Vaatainen numbers (network for the five Kotawala models)
	$(PY) pipeline/replicate_prior.py

rerun:           ## run-to-run variation of archived runs (network)
	$(PY) pipeline/rerun_noise.py

crosscheck:      ## second-implementation re-derivation of key numbers -> results/crosscheck.json
	$(PY) pipeline/crosscheck.py

figures:
	$(PY) pipeline/figures.py

report:          ## tech report PDF (needs LaTeX)
	$(PY) pipeline/report_numbers.py
	cd report && latexmk -pdf -interaction=nonstopmode -quiet report.tex

test:
	$(PY) -m pytest -q

lint:
	ruff check . && ruff format --check .
