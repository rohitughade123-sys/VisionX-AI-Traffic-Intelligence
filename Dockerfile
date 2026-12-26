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
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir fastapi uvicorn[standard] python-multipart pyyaml numpy opencv-python-headless

COPY backend/ ./backend/
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

# Precomputed demo assets (vision.db, annotated MP4s, crops, plates, demos/manifest.json)
# should be mounted or baked into /app/data during deployment.
ENV VISIONX_DEMO_ONLY=1
ENV VISIONX_DATA=/app/data
ENV PORT=8000

EXPOSE 8000
WORKDIR /app/backend
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT}"]
