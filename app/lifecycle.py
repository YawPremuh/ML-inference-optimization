from app.execution import InferencePool
import os
import logging
from io import BytesIO
from contextlib import asynccontextmanager
from statistics import median
from time import perf_counter
import torch
from fastapi import FastAPI
from PIL import Image
from app.model import predict_image
from app.runtimes.factory import create_runtime
from app.runtimes.base import InferenceRuntime


logger = logging.getLogger("uvicorn.error")


def create_warmup_image() -> bytes:
    """Generate a synthetic JPEG without external image dependencies."""

    buffer = BytesIO()

    image = Image.new(
        "RGB",
        (640, 480),
        color=(128, 128, 128)
    )

    image.save(buffer, format="JPEG")

    return buffer.getvalue()


def warmup_model(
    runtime: InferenceRuntime,
    runs: int = 6
) -> list[float]:
    """Warm up model execution using synthetic tensors."""

    batch = torch.zeros(1, 3, 224, 224)

    samples = []

    for _ in range(runs):

        start = perf_counter()

        logits = runtime.infer(batch)

        samples.append((perf_counter() - start) * 1000)

        if (
            logits.shape != (1, 1000)
            or not torch.isfinite(logits).all()
        ):
            raise RuntimeError("Invalid ResNet-18 output during warmup")

    return samples


def warmup_pipeline(
    runtime: InferenceRuntime,
    runs: int = 6
) -> list[float]:
    """Warm up decoding, preprocessing, inference and postprocessing."""

    image_bytes = create_warmup_image()

    samples = []

    for _ in range(runs):

        start = perf_counter()

        with Image.open(BytesIO(image_bytes)) as image:

            image.load()

            predictions = predict_image(image, runtime)

        elapsed = (perf_counter() - start) * 1000

        samples.append(elapsed)

        if (
            len(predictions) != 3
            or not all(
                0 <= prediction["Confidence"] <= 100
                for prediction in predictions
            )
        ):
            raise RuntimeError("Invalid predictions during pipeline warmup")

    return samples


@asynccontextmanager
async def lifespan(app: FastAPI):

    startup_start = perf_counter()

    strategy = os.getenv(
        "WARMUP_STRATEGY",
        "model"
    ).strip().lower()

    if strategy not in {"none", "model", "pipeline"}:
        raise ValueError(
            f"Invalid WARMUP_STRATEGY={strategy!r}. "
            "Use none, model or pipeline."
        )

    # Initialize inference runtime
    start = perf_counter()

    runtime = create_runtime()

    load_ms = (perf_counter() - start) * 1000

    # Execute selected warmup strategy
    warmup_start = perf_counter()

    if strategy == "model":
        samples = warmup_model(runtime)

    elif strategy == "pipeline":
        samples = warmup_pipeline(runtime)

    else:
        samples = []

    warmup_ms = (perf_counter() - warmup_start) * 1000

    startup_ms = (perf_counter() - startup_start) * 1000

    # Log initialization metrics
    logger.info(
        "runtime=%s strategy=%s load=%.2f ms "
        "warmup=%.2f ms startup=%.2f ms",
        type(runtime).__name__,
        strategy,
        load_ms,
        warmup_ms,
        startup_ms
    )

    if samples:
        logger.info(
            "first_pass=%.2f ms warm_median=%.2f ms",
            samples[0],
            median(samples[1:])
        )

    app.state.pool = InferencePool()
    app.state.runtime = runtime
    app.state.warmup_strategy = strategy

    try:
        yield

    finally:
        await app.state.pool.close()
        del app.state.pool
        del app.state.runtime
        del app.state.warmup_strategy

        logger.info("Inference runtime released")