# syntax=docker/dockerfile:1
# Image CPU-only cho API sắc thái tiếng Việt (ViSoBERT) — không cần GPU/CUDA.
FROM python:3.12-slim

# Không sinh file .pyc, log không bị buffer (thấy print ngay trên Docker logs)
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

WORKDIR /app

# Cài phụ thuộc trước (tận dụng cache layer khi chỉ đổi code).
# req-cpu.txt đã trỏ --extra-index-url .../whl/cpu nên kéo torch bản CPU nhẹ.
COPY req-cpu.txt ./
RUN pip install --no-cache-dir -U pip && \
    pip install --no-cache-dir -r req-cpu.txt

# Copy code + giao diện + trọng số mô hình đã fine-tune.
COPY app.py ./
COPY templates/ ./templates/
COPY visobert_finetuned/ ./visobert_finetuned/

EXPOSE 9087

# Chạy bằng uvicorn nhiều worker cho production. Chỉnh số worker qua biến WEB_CONCURRENCY.
# Mỗi worker nạp 1 bản mô hình (~0.4GB) nên cân nhắc RAM khi tăng.
ENV WEB_CONCURRENCY=1
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port 9087 --workers ${WEB_CONCURRENCY}"]
