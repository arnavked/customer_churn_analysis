"""Vercel HTTP entry point for the dashboard and scoring API."""

import hmac
import os

from starlette.middleware.wsgi import WSGIMiddleware
from starlette.responses import JSONResponse

from churn_api.main import app
from dashboard.app import server as dashboard_server


class PredictionKeyMiddleware:
    """Keep public deployments from exposing an unauthenticated scoring route."""

    def __init__(self, application):
        self.application = application

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("path") != "/predict":
            await self.application(scope, receive, send)
            return

        expected_key = os.getenv("PREDICTION_API_KEY", "")
        if not expected_key:
            response = JSONResponse(
                {
                    "detail": (
                        "Prediction is disabled. Configure PREDICTION_API_KEY "
                        "to enable this endpoint."
                    )
                },
                status_code=503,
            )
            await response(scope, receive, send)
            return

        headers = dict(scope.get("headers", []))
        supplied_key = headers.get(b"x-api-key", b"").decode(
            "utf-8", errors="replace"
        )
        if not supplied_key or not hmac.compare_digest(supplied_key, expected_key):
            response = JSONResponse(
                {"detail": "A valid X-API-Key is required."},
                status_code=401,
            )
            await response(scope, receive, send)
            return

        await self.application(scope, receive, send)


# Keep the API routes first; Dash handles the remaining paths at "/".
app.mount("/", WSGIMiddleware(dashboard_server), name="dashboard")
app.add_middleware(PredictionKeyMiddleware)
