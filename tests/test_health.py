import asyncio
import json
import pytest
from app.main import app


async def get(path):
    """Send an in-process ASGI GET request."""

    messages = []

    async def send(message):
        messages.append(message)

    async def receive():
        return {
            "type": "http.request",
            "body": b""
        }

    scope = {
        "type": "http",
        "method": "GET",
        "path": path,
        "headers": [],
        "query_string": b""
    }

    await app(scope, receive, send)

    status_code = messages[0]["status"]
    response = json.loads(messages[-1]["body"])

    return status_code, response


@pytest.mark.parametrize(
    "name, expected",
    [
        ("pytorch", "PyTorchRuntime"),
        ("onnx", "ONNXRuntime")
    ]
)
def test_health_lifecycle(monkeypatch, name, expected):
    """Test health endpoints throughout the application lifecycle."""

    monkeypatch.setenv("INFERENCE_RUNTIME", name)

    async def check():

        # Application is responsive without a loaded model
        assert await get("/live") == (
            200, {"status": "alive"}
        )

        # Runtime has not been initialized
        assert (await get("/ready"))[0] == 503

        # Start application lifecycle
        async with app.router.lifespan_context(app):

            # General health check
            assert await get("/health") == (200, {"status": "healthy"})

            # Liveness check
            assert await get("/live") == (200, {"status": "alive"})

            # Readiness and runtime identification
            assert await get("/ready") == (
                200,
                {
                    "status": "ready",
                    "runtime": expected
                }
            )

        # Runtime should be unavailable after shutdown
        assert (await get("/ready"))[0] == 503

    asyncio.run(check())