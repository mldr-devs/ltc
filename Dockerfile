FROM python:3.12-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.10.4 /uv /uvx /bin/
RUN apt-get update && apt-get install -y --no-install-recommends git make ca-certificates less procps \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 -s /bin/bash dev \
    && mkdir -p /opt/venv /opt/julia_depot /workspace && chown dev:dev /opt/venv /opt/julia_depot /workspace
USER dev

ENV UV_PROJECT_ENVIRONMENT=/opt/venv VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH \
    UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never JULIA_DEPOT_PATH=/opt/julia_depot PYTHONPATH=/workspace
WORKDIR /workspace

COPY --chown=dev pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --extra cuda --extra symbolic
# Installs Julia + SymbolicRegression into /opt/venv/julia_env (the path the Makefile's LD_PRELOAD expects).
RUN python -c "import pysr"
