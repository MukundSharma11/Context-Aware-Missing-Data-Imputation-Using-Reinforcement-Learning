# Linux x86-64 environment used to produce results/final.
#   docker build --platform linux/amd64 -t cmab-impute .
#   docker run --rm --platform linux/amd64 -v "$PWD/results:/app/results" cmab-impute
FROM --platform=linux/amd64 python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
        torch==2.8.0+cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps -e .
COPY configs ./configs
COPY scripts ./scripts
COPY data ./data
COPY tests ./tests

ENTRYPOINT ["python", "scripts/run_pipeline.py"]
CMD ["--config", "configs/final.yaml"]
