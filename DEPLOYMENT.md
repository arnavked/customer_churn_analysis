# Docker deployment

This repository includes a Docker Compose setup for running the pipeline, scoring API, and dashboard on one Docker host.

## Start the stack

Install Docker Engine with the Compose v2 plugin. From the repository root, copy .env.example to .env and set a long random MONITORING_API_KEY if delayed-outcome feedback is required. The .env file is ignored by Git.

Build and start the stack:

    docker compose up --build

The pipeline container downloads the benchmark dataset when it is not already present, trains and evaluates the model, and writes its artifacts to persistent volumes. Compose starts the API and dashboard after the pipeline exits successfully. FastAPI runs under Uvicorn; the dashboard runs under Gunicorn.

- Dashboard: http://127.0.0.1:8050
- API health: http://127.0.0.1:8000/health
- API schema: http://127.0.0.1:8000/docs
- Monitoring summary: http://127.0.0.1:8000/monitoring/summary

Both host ports bind to 127.0.0.1 by default. The data and reports are stored in Docker named volumes called churn-data and churn-reports.

## Delayed outcomes and monitoring

Predictions receive a generated prediction_id. When a later churn outcome is known, send that ID and the observed label to POST /outcomes with the X-Monitoring-Token header. The request body contains an outcomes array; each entry has prediction_id and churned.

The API persists only prediction IDs, timestamps, probabilities, decisions, and later outcome labels. It does not retain raw input fields. The monitoring summary compares recent score distributions with the training out-of-fold baseline. PSI bands are heuristic and should be replaced or tuned against an operating policy before they are used as alerts. Performance metrics remain unavailable until enough outcomes arrive.

To refresh the benchmark and model artifacts:

    docker compose run --build --rm pipeline
    docker compose restart api dashboard

## Hosting on a server

The Compose file is provider-neutral and can run on a private VM or another Docker host. Keep the services bound to loopback and put a reverse proxy on the same host for HTTPS, authentication, and request limits. The prediction route does not have built-in authentication; do not publish it directly to an untrusted network.

Set MONITORING_API_KEY through the host's secret manager or an untracked .env file. Never commit the secret. Keep the named data and reports volumes between container updates, and back up the monitoring SQLite database if its history matters.

The repository does not select or configure a cloud provider. A public rollout needs a provider, persistent-volume configuration, domain, TLS, and an access-control plan.
