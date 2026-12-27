FROM python:3.11-slim

WORKDIR /app

# System dependencies for OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml README.md class_indices.json ./
COPY optisort/ ./optisort/
COPY dataset/ ./dataset/
COPY app.py detect.py train.py val.py export.py train_classifier.py predict_classifier.py ./

RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir -e . --no-deps

EXPOSE 8501

HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

ENTRYPOINT ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
