# AgentGym base & sandbox container image (Python 3.11)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --shell /bin/bash agent
WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY docs/ ./docs/
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY configs/ ./configs/
COPY tests/ ./tests/

RUN pip install --upgrade pip \
    && pip install -e ".[dev,analysis]" \
    && python -m playwright install --with-deps chromium

USER agent
CMD ["pytest", "-p", "no:cacheprovider", "-v"]
