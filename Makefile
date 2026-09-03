# Kavach. On Windows without GNU make, use  .\make.ps1 <target>  instead.
.PHONY: help doctor setup test lint train serve demo-degrade clean

UV := uv

help:
	@echo "doctor        - environment report (CUDA, ffmpeg codecs, disk)"
	@echo "setup         - create venv and install deps"
	@echo "test          - run pytest"
	@echo "lint          - ruff check"
	@echo "train         - train the spoof detector (phase 2)"
	@echo "serve         - run the FastAPI server (phase 5)"
	@echo "demo-degrade  - before/after codec degradation demo (phase 1)"

doctor:
	$(UV) run python scripts/doctor.py

setup:
	$(UV) sync --extra dev

test:
	$(UV) run pytest

lint:
	$(UV) run ruff check src scripts tests

train:
	$(UV) run python scripts/train.py $(ARGS)

serve:
	$(UV) run uvicorn kavach.serving.app:app --host 0.0.0.0 --port 8000 --reload

demo-degrade:
	$(UV) run python scripts/demo_degrade.py $(ARGS)

clean:
	$(UV) run python -c "import shutil,pathlib; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__')]"
