FROM python:3.11-slim

# Build with RUN_PIPELINE=0 to skip generating data at build time
# (then mount data/ and artefacts/ at run time).
ARG RUN_PIPELINE=1

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# LightGBM needs the OpenMP runtime.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml ./
COPY .streamlit ./.streamlit
COPY src ./src
COPY data ./data
COPY app ./app
COPY scripts ./scripts
RUN pip install .

# Optional: regenerate the synthetic ERP and run every stage so the dashboard has artefacts.
RUN if [ "$RUN_PIPELINE" = "1" ]; then \
        python -m data.generate \
        && python -m src.clean \
        && python -m src.clean.score \
        && python -m src.classify \
        && python -m src.forecast \
        && python -m src.recommend \
        && python -m src.backtest; \
    fi

EXPOSE 8501

CMD ["streamlit", "run", "app/dashboard.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
