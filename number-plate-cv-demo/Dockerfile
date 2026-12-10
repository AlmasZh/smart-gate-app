# Stage 1: Build virtual environment, install CPU PyTorch/EasyOCR/ONNX ALPR models, and pre-download weights
FROM python:3.12-slim AS builder

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt && \
    pip uninstall -y opencv-python || true && \
    pip install --no-cache-dir --force-reinstall --no-deps "opencv-python-headless>=4.10.0"

RUN mkdir -p /opt/easyocr && \
    for i in 1 2 3; do \
        python -c "import easyocr; easyocr.Reader(['en'], gpu=False, model_storage_directory='/opt/easyocr', verbose=False)" && break || sleep 3; \
    done

RUN python -c "from open_image_models import create_detector; from fast_plate_ocr import LicensePlateRecognizer; create_detector('yolo-v9-s-608-license-plate-end2end'); LicensePlateRecognizer('cct-s-v1-global-model')"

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

RUN adduser --disabled-password --gecos "" appuser

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/easyocr /opt/easyocr
COPY --from=builder /root/.cache /home/appuser/.cache
COPY smart_gate ./smart_gate
COPY service.py ./service.py

RUN chown -R appuser:appuser /app /opt/easyocr /home/appuser/.cache
USER appuser

EXPOSE 8001

CMD ["uvicorn", "service:app", "--host", "0.0.0.0", "--port", "8001"]
