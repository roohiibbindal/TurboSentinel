# Linux/macOS/CI convenience targets. Windows CMD equivalents are in README.md.
PY ?= python

.PHONY: install data pipeline train monitor retrain api ui test lint docker diagrams screenshots
install:      ; $(PY) -m pip install -r requirements-dev.txt
data:         ; $(PY) -m src.data.download && $(PY) -m src.data.ingest --to-db && $(PY) -m src.data.eda
pipeline: data
	$(PY) -m src.features.build
	$(PY) -m src.training.train
	$(PY) -m src.monitoring.simulate
train:        ; $(PY) -m src.training.train
monitor:      ; $(PY) -m src.monitoring.simulate
retrain:      ; $(PY) -m src.training.retrain --epochs 10
api:          ; uvicorn app.main:app --host 127.0.0.1 --port 8000
ui:           ; streamlit run frontend/app.py
test:         ; pytest --cov
lint:         ; ruff check src app tests frontend scripts
docker:       ; docker compose up --build
diagrams:     ; $(PY) scripts/generate_diagrams.py
screenshots:  ; $(PY) scripts/capture_screenshots.py
