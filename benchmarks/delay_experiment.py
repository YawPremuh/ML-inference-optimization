"""Local single-worker experiment. Run with python -m benchmarks.delay_experiment."""
import argparse
from contextlib import asynccontextmanager
import logging
from time import sleep
from unittest.mock import patch


def wrap_lifespan(original, delay_ms):
    @asynccontextmanager
    async def experiment(app):
        async with original(app):
            runtime = app.state.runtime
            infer = runtime.infer

            def timed(batch):
                if delay_ms:
                    sleep(delay_ms / 1000)
                return infer(batch)

            logging.getLogger("uvicorn.error").warning(
                "Experiment only: %s delay=%d ms after warmup",
                type(runtime).__name__, delay_ms)
            with patch.object(runtime, "infer", timed):
                yield
    return experiment


if __name__ == "__main__":
    import os
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--delay-ms", type=int, choices=[0, 5], required=True)
    args = parser.parse_args()
    os.environ.update(INFERENCE_RUNTIME="pytorch", WARMUP_STRATEGY="model", BENCHMARK_INFO="1")
    from app.main import app
    app.router.lifespan_context = wrap_lifespan(app.router.lifespan_context, args.delay_ms)
    uvicorn.run(app, host="127.0.0.1", port=8000, access_log=False)
