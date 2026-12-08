# parts-demand build targets. `make pipeline` runs every stage; `make all` also runs tests and figcheck.
PY       ?= .venv/bin/python
IMAGE    ?= parts-demand
RUN_PIPELINE ?= 1

.PHONY: setup data clean wipe classify forecast recommend backtest pipeline test lint app readme figcheck all docker-build docker-run

setup:
	uv venv --python 3.11 .venv
	uv pip install --python .venv/bin/python -e ".[dev]"

data:
	$(PY) -m data.generate

# Stage 1 (clean and score). Named `clean`, not `remove`: see `wipe` below.
clean:
	$(PY) -m src.clean
	$(PY) -m src.clean.score

# Deletes generated inputs and artefacts (data/raw, data/clean, artefacts, mlruns).
# Keeps results/ and data/ground_truth/. Regenerate with `make data`.
wipe:
	rm -rf data/raw/* data/clean/* artefacts/* mlruns

classify:
	$(PY) -m src.classify

forecast:
	$(PY) -m src.forecast

recommend:
	$(PY) -m src.recommend

backtest:
	$(PY) -m src.backtest

pipeline: data clean classify forecast recommend backtest

test:
	.venv/bin/pytest -q

lint:
	.venv/bin/ruff check src app data tests

app:
	.venv/bin/streamlit run app/dashboard.py

readme:
	$(PY) scripts/render_readme.py

figcheck:
	$(PY) scripts/check_figures.py

all: pipeline test figcheck

docker-build:
	docker build --build-arg RUN_PIPELINE=$(RUN_PIPELINE) -t $(IMAGE) .

docker-run:
	docker run --rm -p 8501:8501 $(IMAGE)
