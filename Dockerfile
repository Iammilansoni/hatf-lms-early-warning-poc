# ---------------------------------------------------------------------------
# One image, two entry points (API and dashboard) - selected by the command.
# CPU-only: the PyTorch CPU wheel keeps the image roughly 2 GB smaller than the
# default CUDA build, which matters for a POC nobody wants to wait to pull.
# ---------------------------------------------------------------------------
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    HATF_CONFIG=demo.yaml

WORKDIR /app

# Torch first, from the CPU index, so the CUDA wheels are never resolved.
RUN pip install --no-cache-dir torch>=2.2 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY config/ ./config/
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY tests/ ./tests/
COPY pyproject.toml Makefile README.md ./

# Artifacts and data are produced at build time so the container starts ready to
# demo. Mount volumes over these paths to keep them on the host instead.
RUN mkdir -p data/raw data/processed artifacts/model artifacts/metrics \
             artifacts/fairness artifacts/explanations artifacts/plots artifacts/predictions \
 && python -m src.data.generate_synthetic --config demo.yaml \
 && python -m src.features.build_features --config demo.yaml \
 && python -m src.models.train --config demo.yaml \
 && python -m src.models.predict --config demo.yaml \
 && python -m scripts.generate_sample_outputs --config demo.yaml

EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status==200 else 1)" || exit 1

# Default: the API. Override to run the dashboard:
#   docker run -p 8501:8501 hatf-poc streamlit run src/dashboard/app.py --server.address 0.0.0.0
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
