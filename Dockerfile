# 1. Build the web page.
FROM node:24-slim AS frontend
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# 2. Convert the model. PyTorch is needed only here and stays behind.
FROM python:3.12-slim AS model
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /bin/uv
WORKDIR /build
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-default-groups --group export --no-cache
COPY scripts/export_model.py scripts/
RUN uv run --no-sync python scripts/export_model.py

# 3. Only the packages that the service needs.
FROM python:3.12-slim AS packages
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /bin/uv
WORKDIR /srv
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-default-groups --no-cache

# 4. The final image: no Node.js, no PyTorch, no build tools.
FROM python:3.12-slim
WORKDIR /srv
ENV PATH="/srv/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN useradd --uid 1000 --no-create-home app
COPY --from=packages /srv/.venv .venv
COPY --from=model /build/models/heron.onnx models/
COPY --from=frontend /build/dist frontend/dist
COPY app/ app/
USER 1000
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s CMD \
    ["python", "-c", "from urllib.request import urlopen; urlopen('http://localhost:8000/api/v1/health')"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
