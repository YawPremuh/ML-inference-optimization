import os
from io import BytesIO
from time import perf_counter
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from app import metrics
from PIL import Image
from app.lifecycle import lifespan
from app.model import predict_image


app = FastAPI(
    lifespan=lifespan,
    title="ML Inference Optimization & Serving Platform",
    description="ResNet18 inference API for ML systems performance experiments.",
)


class PredictionTiming:
    """Measure server-side prediction request latency."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):

        # Only instrument POST /predict
        if (
            scope["type"] != "http"
            or scope["path"] != "/predict"
            or scope["method"] != "POST"
        ):
            return await self.app(scope, receive, send)

        # Create request-specific timing storage
        timings = {}

        scope.setdefault("state", {})["timings"] = timings

        start = perf_counter()

        backend = getattr(app.state, "runtime", None)
        runtime = type(backend).__name__ if backend is not None else "unavailable"
        status = 500

        async def send_timed(message):
            nonlocal status

            if message["type"] == "http.response.start":

                status = message["status"]
                pod_name = os.getenv("POD_NAME")

                if pod_name:
                    message.setdefault("headers", []).append(
                        (b"x-pod-name", pod_name.encode("ascii"))
                    )

                timings["total"] = (
                    perf_counter() - start
                ) * 1000

                value = ", ".join(
                    f"{name};dur={ms:.3f}"
                    for name, ms in timings.items()
                )

                message.setdefault("headers", []).append(
                    (b"server-timing", value.encode())
                )

            await send(message)

        with metrics.active.labels(runtime).track_inprogress():
            try:
                await self.app(scope, receive, send_timed)
            finally:
                metrics.record(runtime, status, timings)


app.add_middleware(PredictionTiming)


@app.get("/metrics", include_in_schema=False)
def scrape_metrics():
    return Response(generate_latest(metrics.registry),
                    headers={"Content-Type": CONTENT_TYPE_LATEST})


@app.get("/")
def root():
    return {
        "message": "ML Inference Optimization & Serving Platform"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


@app.get("/live")
async def live():
    return {
        "status": "alive"
    }


@app.get("/ready")
async def ready(request: Request):

    runtime = getattr(request.app.state, "runtime", None)

    if runtime is None:
        raise HTTPException(
            status_code=503,
            detail="Runtime unavailable"
        )

    return {
        "status": "ready",
        "runtime": type(runtime).__name__
    }


@app.post("/predict")
async def predict(
    request: Request,
    file: UploadFile = File(...)
):

    if (
        file.content_type is None
        or not file.content_type.startswith("image/")
    ):
        raise HTTPException(
            status_code=400,
            detail="Error: Uploaded file must be an image."
        )

    contents = await file.read()

    predictions = await request.app.state.pool.run(
        run_pipeline, contents, request.app.state.runtime, request.state.timings
    )

    return {
        "filename": file.filename,
        "predictions": predictions
    }


def run_pipeline(contents, runtime, timings):
    # Measure image decoding
    start = perf_counter()

    try:
        image = Image.open(BytesIO(contents))
        image.load()

    except (
        OSError,
        ValueError,
        Image.DecompressionBombError
    ) as error:

        raise HTTPException(
            status_code=400,
            detail="Invalid image"
        ) from error

    with image:

        timings["decode"] = (
            perf_counter() - start
        ) * 1000

        return predict_image(
            image,
            runtime,
            timings=timings
        )

# Expose diagnostic information only during local benchmarking.
if os.getenv("BENCHMARK_INFO") == "1":
    from app.benchmark_info import server_info
    app.add_api_route("/benchmark-info", server_info, methods=["GET"])
