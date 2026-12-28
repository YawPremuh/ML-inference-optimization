import asyncio
import json
from pathlib import Path

import pytest

from app.main import app


async def post(data):
    body = (b'--test\r\nContent-Disposition: form-data; name="file"; filename="dog2.jpg"\r\n'
            b'Content-Type: image/jpeg\r\n\r\n' + data + b'\r\n--test--\r\n')
    messages = []
    sent = False

    async def receive():
        nonlocal sent
        if sent:
            await asyncio.Event().wait()
        sent = True
        return {"type": "http.request", "body": body}

    async def send(message):
        messages.append(message)

    scope = dict(type="http", method="POST", path="/predict", query_string=b"",
                 headers=[(b"content-type", b"multipart/form-data; boundary=test")])
    await app(scope, receive, send)
    header = dict(messages[0]["headers"])[b"server-timing"].decode()
    timings = dict(item.split(";dur=") for item in header.split(", "))
    body = b"".join(m.get("body", b"") for m in messages)
    return messages[0]["status"], json.loads(body), timings


@pytest.mark.parametrize("backend", ["pytorch", "onnx"])
def test_timing(monkeypatch, backend):
    monkeypatch.setenv("INFERENCE_RUNTIME", backend)

    async def check():
        async with app.router.lifespan_context(app):
            status, result, times = await post(Path("images/dog2.jpg").read_bytes())
            assert status == 200
            assert set(result) == {"filename", "predictions"}
            assert result["filename"] == "dog2.jpg"
            assert len(result["predictions"]) == 3
            assert result["predictions"][0]["Class"] == "German shepherd"
            assert set(times) == {"queue", "decode", "preprocess", "inference", "postprocess", "total"}
            assert all(0 <= float(t) <= float(times["total"]) for t in times.values())
            status, _, times = await post(b"broken")
            assert status == 400
            assert set(times) == {"queue", "total"}

    asyncio.run(check())


@pytest.mark.parametrize("backend", ["pytorch", "onnx"])
def test_prediction_metrics(monkeypatch, backend):
    from app.metrics import registry
    monkeypatch.setenv("INFERENCE_RUNTIME", backend)

    async def check():
        async with app.router.lifespan_context(app):
            runtime = type(app.state.runtime).__name__

            def sample(name, **labels):
                return registry.get_sample_value(
                    "ml_prediction_" + name, dict(runtime=runtime, **labels)
                ) or 0

            def counts():
                return [sample("requests_total", status=s) for s in ("200", "400")] + [
                    sample("duration_seconds_count", stage=s) for s in ("total", "inference")
                ]

            before = counts()
            initial = sample("duration_seconds_sum", stage="inference")
            _, _, times = await post(Path("images/dog2.jpg").read_bytes())
            await post(b"broken")
            assert [a-b for a, b in zip(counts(), before)] == [1, 1, 2, 1]
            assert sample("in_flight") == 0
            elapsed = sample("duration_seconds_sum", stage="inference") - initial
            assert elapsed == pytest.approx(float(times["inference"]) / 1000, abs=1e-6)
            messages = []

            async def send(message):
                messages.append(message)

            async def receive():
                return {"type": "http.request", "body": b""}

            previous = counts()
            await app(dict(type="http", method="GET", path="/metrics", headers=[],
                           query_string=b""), receive, send)
            assert messages[0]["status"] == 200
            assert dict(messages[0]["headers"])[b"content-type"].startswith(b"text/plain")
            body = messages[-1]["body"]
            assert b"ml_prediction_duration_seconds_bucket" in body
            assert runtime.encode() in body
            assert counts() == previous

    asyncio.run(check())


def test_live_and_overload_during_inference(monkeypatch):
    import threading
    from app import main

    entered = threading.Event()
    release = threading.Event()
    monkeypatch.setenv("INFERENCE_WORKERS", "1")
    monkeypatch.setenv("INFERENCE_QUEUE_SIZE", "0")

    def blocked(*args):
        entered.set()
        assert release.wait(5)
        return []

    monkeypatch.setattr(main, "run_pipeline", blocked)

    async def check():
        async with app.router.lifespan_context(app):
            async def get(path):
                messages = []

                async def receive():
                    return {"type": "http.request", "body": b""}

                async def send(message):
                    messages.append(message)

                await app(dict(type="http", method="GET", path=path,
                               query_string=b"", headers=[]), receive, send)
                return messages[0]["status"]

            job = asyncio.create_task(post(b"test"))
            try:
                assert await asyncio.to_thread(entered.wait, 2)
                for path in ("/live", "/ready", "/metrics"):
                    assert await asyncio.wait_for(get(path), 2) == 200
                job.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await job
                assert (await post(b"test"))[0] == 503
            finally:
                release.set()

    asyncio.run(check())
