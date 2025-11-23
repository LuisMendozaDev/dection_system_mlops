# Multi-stage Dockerfile para FastAPI - Detección de Anomalías en Motores Marinos

# ============ BUILDER STAGE ============
FROM python:3.10-slim as builder

WORKDIR /tmp

# Instalar build essentials
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copiar requirements y crear wheels
COPY requirements.txt .
RUN pip install --no-cache-dir --user wheel setuptools && \
    pip wheel --no-cache-dir --no-deps --wheel-dir /tmp/wheels -r requirements.txt

# ============ RUNTIME STAGE ============
FROM python:3.10-slim

# Metadata
LABEL maintainer="MLOps Team <mlops@company.com>"
LABEL description="FastAPI Service for Anomaly Detection in Marine Diesel Engines"
LABEL version="1.0.0"

# Variables de entorno
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000 \
    HOST=0.0.0.0

WORKDIR /app

# Instalar runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Copiar wheels desde builder
COPY --from=builder /tmp/wheels /tmp/wheels
COPY --from=builder /tmp/requirements.txt .

# Instalar dependencias desde wheels
RUN pip install --no-cache /tmp/wheels/* && \
    rm -rf /tmp/wheels

# Crear usuario no-root
RUN groupadd -r apiuser && useradd -r -g apiuser apiuser

# Copiar código de la aplicación
COPY src/ /app/src/

# Crear directorios necesarios con permisos correctos
RUN mkdir -p /app/data/analyses /app/models /app/logs && \
    chown -R apiuser:apiuser /app

# Cambiar a usuario no-root
USER apiuser

# Healthcheck
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:${PORT}/health || exit 1

# Exponer puerto
EXPOSE ${PORT}

# Entrypoint
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
