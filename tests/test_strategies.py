import asyncio
from unittest.mock import Mock

import pytest
import torch
from app.main import app


@pytest.mark.parametrize("mode,calls", [("none", 0), ("model", 6), ("pipeline", 6)])
def test_strategy(monkeypatch, mode, calls):
    monkeypatch.setenv("WARMUP_STRATEGY", mode)
    runtime = Mock()
    runtime.infer.return_value = torch.ones(1, 1000)
    monkeypatch.setattr("app.lifecycle.create_runtime", lambda: runtime)

    async def check():
        async with app.router.lifespan_context(app):
            assert app.state.warmup_strategy == mode
            assert runtime.infer.call_count == calls
        assert not hasattr(app.state, "warmup_strategy")

    asyncio.run(check())
