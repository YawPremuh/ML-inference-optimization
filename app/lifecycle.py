import logging
from contextlib import asynccontextmanager
from statistics import median
from time import perf_counter
import torch
from fastapi import FastAPI
from app.runtimes.factory import create_runtime

logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI):

    # Measure runtime initialization
    start = perf_counter()

    runtime = create_runtime()

    load_ms = (perf_counter() - start) * 1000

    batch = torch.zeros(1, 3, 224, 224)

    samples = []

    # First inference followed by five warmup runs
    for _ in range(6):

        start = perf_counter()

        logits = runtime.infer(batch)

        samples.append((perf_counter() - start) * 1000)

        # Validate model output
        if logits.shape != (1, 1000) or not torch.isfinite(logits).all():
            raise RuntimeError(
                "Invalid ResNet-18 output during warmup"
            )

    # Log startup performance metrics
    logger.info(
        "%s load=%.2f ms first_inference=%.2f ms warm_median=%.2f ms",
        type(runtime).__name__,
        load_ms,
        samples[0],
        median(samples[1:]),
    )

    # Store initialized runtime
    app.state.runtime = runtime

    try:
        yield
    finally:
        # Release application reference during shutdown
        del app.state.runtime