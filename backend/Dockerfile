# ══════════════════════════════════════════════════════════════════════════════
# HiveMind — Backend Dockerfile (build from repo root: docker build -f backend/Dockerfile .)
# Multi-stage build: builder (deps) → runtime (lean image)
# ══════════════════════════════════════════════════════════════════════════════

# ── Stage 1: Dependency builder ───────────────────────────────────────────────
FROM python:3.12-slim AS builder

WORKDIR /build

# Install build-time system deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies into a dedicated prefix.
# Build context is the repo root so the agent runtime (../runtime) is available.
COPY backend/requirements.txt .
COPY runtime/ /build/runtime/
RUN pip install --upgrade pip \
    && pip install --prefix=/install --no-cache-dir -r requirements.txt \
    && pip install --prefix=/install --no-cache-dir /build/runtime


# ── Stage 2: Runtime image ────────────────────────────────────────────────────
FROM python:3.12-slim AS runtime

# Metadata
LABEL org.opencontainers.image.title="Open Deep Research Backend"
LABEL org.opencontainers.image.version="0.1.0"

# Runtime-only system packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Non-root user for security
RUN groupadd --gid 1001 appgroup \
    && useradd --uid 1001 --gid appgroup --shell /bin/bash --create-home appuser

# Copy installed packages from builder
COPY --from=builder /install /usr/local

WORKDIR /app

# Copy application source
COPY backend/app/ ./app/

# Ensure data directories exist and have correct ownership
RUN mkdir -p data/chroma data/uploads \
    && chown -R appuser:appgroup /app data

USER appuser

# Expose port
EXPOSE 8000

# Health check — calls the /health endpoint
HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Entrypoint
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
