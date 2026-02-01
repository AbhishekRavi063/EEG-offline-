# EEG Motor Imagery Pipeline — reproducible environment
# Build: docker build -t eeg-mi .
# Run:   docker run --rm -v $(pwd)/data:/app/data -v $(pwd)/results:/app/results eeg-mi python run_full_test.py --dataset physionet --compare --quick

FROM python:3.11-slim

WORKDIR /app

# System deps if needed (e.g. for MNE)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libopenblas-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
# Ensure package is importable
ENV PYTHONPATH=/app

# Default: run quick comparison (override with docker run ... <cmd>)
CMD ["python", "run_full_test.py", "--dataset", "physionet", "--compare", "--quick"]
