# Deploying on Vercel

This repository deploys as one Vercel container. The container serves the Dash
dashboard at `/` and the FastAPI endpoints at their existing paths.
The FastAPI package is under `churn_api/` so Vercel does not also package it as a separate function.

## Before importing

Push the deployment files to the repository's `main` branch. Vercel uses
`Dockerfile.vercel`; `vercel.json` selects the Container framework.

During the container build, Vercel installs the Python requirements and runs
`python main.py`. That pipeline downloads the public IBM Telco churn dataset
and generates the data, dashboard files, model, and evaluation outputs needed
at runtime. No dataset API key is required.

## Import and deploy

1. Open [vercel.com/new](https://vercel.com/new) and import
   `arnavked/customer_churn_analysis` from GitHub.
2. Set the root directory to `./`.
3. Confirm the framework is **Container**. If the page still shows the old
   Python preset, cancel that import and start again after the deployment
   commit is visible on GitHub.
4. Leave Build Command, Install Command, and Output Directory at their
   defaults; the Dockerfile handles the build and starts the server.
5. You can leave Environment Variables empty for the dashboard deployment.
6. Click **Deploy**. The first build can take longer than a static site because
   it runs the full data and model pipeline.

## Optional API secrets

No API credential is needed to deploy or view the dashboard.

- `PREDICTION_API_KEY`: set a long random secret to enable `POST /predict`.
  Without it, the scoring endpoint returns `503`. Clients must send the key
  in the `X-API-Key` header.
- `MONITORING_API_KEY`: set a separate long random secret to enable
  `POST /outcomes` and `GET /monitoring/summary`. Clients send it in the
  `X-Monitoring-Token` header.

Add secrets under the Vercel project's **Settings → Environment Variables**.
Do not commit them to GitHub.

## Check the deployment

After Vercel provides the URL, check:

- `/` — interactive dashboard
- `/health` — API and model status
- `/docs` — API documentation
- `/predict` — requires `PREDICTION_API_KEY`; disabled with `503` when unset

The monitoring store uses SQLite in `/tmp` so the container can start without
a database credential. Vercel containers are stateless, so this monitoring
history is temporary and may disappear when an instance is recycled or when a
request is served by another instance. Do not rely on it for durable
monitoring. Persistent monitoring would need a separate database integration.
