# ==============================================================================
# Speech Emotion & Vocal Arousal/Stress Proxy Analyzer - Production Dockerfile
# Optimized for Python 3.11, PyTorch CPU-only runtime & Web Dashboard
# ==============================================================================

FROM python:3.11-slim

# Set environment defaults
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8000 \
    ALLOWED_ORIGINS="*" \
    DEBIAN_FRONTEND=noninteractive

# Install essential system runtime and audio processing libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ffmpeg \
    libsndfile1 \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Upgrade pip and install CPU-optimized PyTorch first (saves ~3GB of unused CUDA packages)
RUN pip install --no-cache-dir --upgrade pip setuptools wheel && \
    pip install --no-cache-dir torch>=2.2.0 torchaudio>=2.2.0 --extra-index-url https://download.pytorch.org/whl/cpu

# Install application dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code, configurations, and web frontend
COPY configs/ configs/
COPY src/ src/
COPY api/ api/
COPY frontend/ frontend/
COPY train.py .

# Copy trained model checkpoints and SpeechBrain pretrained weights
COPY pretrained_models/ pretrained_models/
COPY results/ results/

# Create dynamic directories for baseline profiles and benchmarks
RUN mkdir -p data/baseline_profiles data/collected_benchmark/wavs

# Expose web service port
EXPOSE 8000

# Health check to ensure ASGI service is alive
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://127.0.0.1:8000/health/live || exit 1

# Start FastAPI via Uvicorn on 0.0.0.0
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
