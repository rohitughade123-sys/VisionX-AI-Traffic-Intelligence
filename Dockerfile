# Lightweight single-container image for VisionX precomputed portfolio deployment (Render Free Tier)
FROM node:20-slim AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.10-slim
WORKDIR /app

# Minimal runtime dependencies for serving precomputed SQLite demos, crops, and H.264 MP4s
# (No PyTorch, YOLO, PaddleOCR, or ONNX Runtime installed in demo-only mode)
RUN apt-get update && apt-get install -y --no-install-recommends \
      curl ca-certificates libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir \
      fastapi uvicorn[standard] python-multipart pyyaml numpy opencv-python-headless

COPY backend/ ./backend/
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

# Download, verify SHA-256, and extract the pinned privacy-audited 3-demo bundle into /app/data
ARG DEMO_BUNDLE_TAG=v2.0-demo-assets
ARG DEMO_BUNDLE_URL="https://github.com/rohitughade123-sys/VisionX-AI-Traffic-Intelligence/releases/download/${DEMO_BUNDLE_TAG}/demo_bundle.tar.gz"
ARG DEMO_BUNDLE_SHA256="1c7a96ddddd889aadfadba69cf60ad5082983339b774fc4cf2124dea9305d925"

RUN set -eux; \
    mkdir -p /app/data; \
    curl -fsSL --retry 3 --retry-delay 3 "${DEMO_BUNDLE_URL}" -o /tmp/demo_bundle.tar.gz; \
    echo "${DEMO_BUNDLE_SHA256}  /tmp/demo_bundle.tar.gz" | sha256sum -c -; \
    tar -xzf /tmp/demo_bundle.tar.gz -C /app/data; \
    rm -f /tmp/demo_bundle.tar.gz; \
    test -f /app/data/vision.db; \
    test -f /app/data/demos/manifest.json; \
    test -f /app/data/annotated/demojodh.mp4; \
    test -f /app/data/annotated/demohydr.mp4; \
    test -f /app/data/annotated/demoanpr.mp4

ENV VISIONX_DEMO_ONLY=1
ENV VISIONX_DATA=/app/data
ENV PORT=8000

EXPOSE 8000
WORKDIR /app/backend
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT}"]
