.PHONY: setup test run benchmark docker-build docker-run clean

setup:
	uv sync --frozen

test:
	uv run pytest -v

benchmark:
	uv run python -m src.pipeline --calls 100000 --workers 4

run:
	uv run pytest -q && uv run python -m src.pipeline --calls 100000 --workers 4

docker-build:
	docker build -t yubi-voice-auditor:latest .

docker-run:
	docker run --rm yubi-voice-auditor:latest

clean:
	rm -rf .pytest_cache .hypothesis reports/*.json reports/*.duckdb