FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    MPLBACKEND=Agg \
    CHURN_MODEL_PATH=/app/reports/churn_model.pkl \
    CHURN_METRICS_PATH=/app/reports/model_evaluation.json \
    CHURN_MONITOR_DB=/app/data/monitoring.sqlite3 \
    MONITORING_BASELINE_PATH=/app/data/processed/churn_oof_predictions.csv

WORKDIR /app

RUN apt-get update \
    && apt-get install --no-install-recommends -y libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 10001 churnapp \
    && useradd --system --uid 10001 --gid churnapp --create-home churnapp

COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY --chown=churnapp:churnapp . .
RUN mkdir -p /app/data /app/reports/figures \
    && chown -R churnapp:churnapp /app

USER churnapp

EXPOSE 8000 8050
