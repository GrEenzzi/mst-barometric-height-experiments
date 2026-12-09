CONDA ?= /root/miniconda3/bin/conda
ENV_PREFIX ?= .venv
PYTHON := $(ENV_PREFIX)/bin/python

.PHONY: env install test smoke check-paths clean

env:
	$(CONDA) create -p $(ENV_PREFIX) python=3.11 pip -y

install:
	$(CONDA) run -p $(ENV_PREFIX) python -m pip install -e .

test:
	$(CONDA) run -p $(ENV_PREFIX) python -m pytest -q

smoke:
	$(CONDA) run -p $(ENV_PREFIX) python -c "import barofusion; print(barofusion.__version__)"

check-paths:
	$(CONDA) run -p $(ENV_PREFIX) python scripts/check_paths.py --config configs/paths.example.yaml --allow-missing

clean:
	$(PYTHON) -c "from pathlib import Path; [p.unlink() for p in Path('.').rglob('*.pyc')]"
	find . -type d -name __pycache__ -prune -exec rmdir {} + 2>/dev/null || true
