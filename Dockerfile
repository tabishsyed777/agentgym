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

COPY pyproject.toml ./
COPY docs/ ./docs/
COPY src/ ./src/

RUN pip install --upgrade pip && pip install -e ".[dev]"

USER agent
CMD ["pytest"]
