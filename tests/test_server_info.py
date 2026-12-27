import asyncio
import pytest
from fastapi import Request
from app.benchmark_info import server_info
from app.main import app


@pytest.mark.parametrize("backend", ["onnx", "pytorch"])
def test_server_info(monkeypatch, backend):
    monkeypatch.setenv("INFERENCE_RUNTIME", backend)
    monkeypatch.setenv("WARMUP_STRATEGY", "model")

    async def check():
        async with app.router.lifespan_context(app):
            info = server_info(Request({"type": "http", "app": app}))
            assert info["warmup"] == "model"
            assert info["logical_cpus"]
            assert ("onnxruntime" in info["packages"]) == (backend == "onnx")
            assert "hostname" not in info

    asyncio.run(check())
