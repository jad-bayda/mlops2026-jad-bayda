# Our image: the package + its dependencies, installed with uv on Python 3.11.
FROM python:3.11-slim

# uv, copied from its official image
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PYTHONUNBUFFERED=1

# 1) dependencies only: this layer is cached while uv.lock does not change
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

# 2) our code
COPY README.md ./
COPY src ./src
COPY scripts ./scripts
RUN uv sync --locked --no-dev --no-editable

# the venv's python and mlflow come first on the PATH
ENV PATH="/opt/venv/bin:$PATH"

# no .git inside the image: the commit is passed at build time (CD does it)
ARG GIT_SHA=unknown
ENV GIT_COMMIT=$GIT_SHA

EXPOSE 8000
CMD ["python", "scripts/serve.py"]