"""Bound submitted work per serving process, including running jobs."""
import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore
from time import perf_counter

from fastapi import HTTPException


class InferencePool:
    def __init__(self):
        workers = int(os.getenv("INFERENCE_WORKERS", "1"))
        waiting = int(os.getenv("INFERENCE_QUEUE_SIZE", "16"))
        if workers < 1 or waiting < 0:
            raise ValueError("Require positive INFERENCE_WORKERS and nonnegative INFERENCE_QUEUE_SIZE")
        self.slots = BoundedSemaphore(workers + waiting)
        self.executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="inference")

    async def run(self, fn, contents, runtime, timings):
        if not self.slots.acquire(blocking=False):
            raise HTTPException(503, "Inference capacity reached", headers={"Retry-After": "1"})
        queued = perf_counter()

        def execute():
            timings["queue"] = (perf_counter() - queued) * 1000
            return fn(contents, runtime, timings)

        try:
            future = self.executor.submit(execute)
        except BaseException:
            self.slots.release()
            raise
        # A cancelled HTTP task may leave native inference running.
        future.add_done_callback(lambda _: self.slots.release())
        return await asyncio.wrap_future(future)

    async def close(self):
        await asyncio.to_thread(self.executor.shutdown, wait=True)
