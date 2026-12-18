.PHONY: install train test lint format serve docker clean

install:
	pip install -e ".[api,dev]"

train:
	threatdetect train

test:
	python -m pytest

lint:
	ruff check src tests
	ruff format --check src tests

format:
	ruff format src tests

serve:
	threatdetect serve --model models/detector.joblib

docker:
	docker build -t threatdetect:latest .
	@echo "run: docker run --rm -p 8000:8000 threatdetect:latest"

clean:
	rm -rf models/*.joblib reports/* .pytest_cache .ruff_cache
