.PHONY: setup run test eval lint clean docker-build docker-run download-samples

# === Setup ===
setup:
	python -m pip install -r requirements.txt
	python -m pip install -e .
	@echo "✅ Setup complete. Copy .env.example to .env and add your API keys."

# === Run ===
run:
	streamlit run app/main.py --server.port 8501 --server.headless true

dev:
	streamlit run app/main.py --server.port 8501 --server.runOnSave true

# === Testing ===
test:
	pytest tests/ -v --tb=short

test-cov:
	pytest tests/ -v --cov=src --cov-report=html --cov-report=term-missing

# === Evaluation ===
eval:
	python -m src.evaluation.eval_runner --output data/eval_datasets/results.json

# === Code Quality ===
lint:
	ruff check src/ tests/ app/
	ruff format --check src/ tests/ app/

format:
	ruff check --fix src/ tests/ app/
	ruff format src/ tests/ app/

# === Data ===
download-samples:
	python scripts/download_sample_filings.py

build-eval:
	python scripts/build_eval_dataset.py

# === Docker ===
docker-build:
	docker compose build

docker-run:
	docker compose up -d

docker-down:
	docker compose down

# === Cleanup ===
clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache htmlcov .ruff_cache
	rm -rf data/indices/*.faiss data/indices/*.pkl
