# Multi-stage production container for Voxora
FROM python:3.11-slim as base

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLCONFIGDIR=/tmp/.matplotlib

# Install system audio libraries and FFmpeg
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    ffmpeg \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application source code
COPY . /app/

# Expose FastAPI (8000) and Gradio Dashboard (7860) ports
EXPOSE 8000 7860

# Default entrypoint: launch FastAPI serving API
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

