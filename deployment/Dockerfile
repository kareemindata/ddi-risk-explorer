FROM python:3.11-slim

WORKDIR /app

# System dependencies for RDKit + curl for the Docker healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
    libxrender1 libxext6 curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first (layer cache)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source
COPY src/ ./src/
COPY artifacts/ ./artifacts/
COPY .env.example .env

# Expose API port
EXPOSE 8000

CMD ["uvicorn", "src.ddi_risk_explorer.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
