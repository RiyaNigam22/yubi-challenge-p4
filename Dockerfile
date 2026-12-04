FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1

WORKDIR /app

# Install pinned uv package manager
RUN pip install --no-cache-dir uv==0.7.12

# Copy dependency manifests first for layer caching
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# Copy source and test suites
COPY src/ ./src/
COPY tests/ ./tests/
COPY README.md SUBMISSION.md Makefile ./

RUN mkdir -p /app/reports

# One-command default execution: runs invariant tests + 100,000-call benchmark
CMD ["uv", "run", "--frozen", "python", "-m", "src.pipeline", "--calls", "100000", "--workers", "4"]