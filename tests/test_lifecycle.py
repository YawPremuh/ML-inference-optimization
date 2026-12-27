import asyncio
from unittest.mock import Mock
import pytest
import torch
from app.main import app


def test_warmup_and_cleanup(monkeypatch):
    """Verify model warmup and runtime cleanup."""

    runtime = Mock()
    runtime.infer.return_value = torch.zeros(1, 1000)

    monkeypatch.setattr("app.lifecycle.create_runtime", lambda: runtime)

    async def check():

        async with app.router.lifespan_context(app):

            # Verify runtime was initialized
            assert app.state.runtime is runtime

            # Verify six inference calls
            assert runtime.infer.call_count == 6

        # Verify cleanup after shutdown
        assert not hasattr(app.state, "runtime")

    asyncio.run(check())


@pytest.mark.parametrize(
    "output",
    [
        torch.zeros(1, 10),
        torch.full((1, 1000), float("nan"))
    ]
)
def test_reject_invalid_output(monkeypatch, output):
    """Reject invalid model outputs during startup."""

    runtime = Mock()
    runtime.infer.return_value = output

    monkeypatch.setattr("app.lifecycle.create_runtime", lambda: runtime)

    async def check():

        with pytest.raises(RuntimeError, match="warmup"):

            async with app.router.lifespan_context(app):
                pytest.fail("Invalid runtime accepted")

        assert not hasattr(app.state, "runtime")

    asyncio.run(check())