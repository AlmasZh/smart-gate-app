# Stage 1: Build virtual environment, install CPU PyTorch/EasyOCR, and pre-download models
FROM python:3.12-slim AS builder

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt && \
    mkdir -p /opt/easyocr && \
    python -c "import easyocr; easyocr.Reader(['en'], gpu=False, model_storage_directory='/opt/easyocr', verbose=False)"

# Stage 2: Minimal runtime image
FROM python:3.12-slim AS runtime

RUN apt-get update && \
    apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 && \
    rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    EASYOCR_MODULE_PATH="/opt/easyocr"

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/easyocr /opt/easyocr
COPY smart_gate ./smart_gate
COPY service.py ./service.py

RUN adduser --disabled-password --gecos "" appuser && \
    chown -R appuser:appuser /app /opt/easyocr
USER appuser

EXPOSE 8001

CMD ["uvicorn", "service:app", "--host", "0.0.0.0", "--port", "8001"]
