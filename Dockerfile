# syntax=docker/dockerfile:1
# Stage 1: install the package and train a demo model so the image is self-contained.
# In production, replace the training step with a COPY/mount of a vetted, versioned model artifact.
FROM python:3.12-slim AS builder
WORKDIR /build
COPY pyproject.toml ./
COPY src ./src
COPY configs ./configs
RUN pip install --no-cache-dir ".[api]" && \
    mkdir -p /build/models /build/reports && \
    threatdetect train

# Stage 2: minimal runtime, non-root.
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 \
    THREATDETECT_MODEL=/app/models/detector.joblib
WORKDIR /app
COPY --from=builder /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=builder /usr/local/bin/threatdetect /usr/local/bin/uvicorn /usr/local/bin/
COPY --from=builder /build/models ./models
COPY --from=builder /build/reports ./reports
RUN useradd --system --uid 10001 appuser && chown -R appuser /app
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"
CMD ["uvicorn", "threatdetect.api:app", "--host", "0.0.0.0", "--port", "8000"]
