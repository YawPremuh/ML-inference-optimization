import pytest
from app.runtimes.factory import create_runtime


@pytest.mark.parametrize("name, expected", [
    (None, "PyTorchRuntime"),
    ("pytorch", "PyTorchRuntime"),
    ("onnx", "ONNXRuntime"),
])
def test_selection(monkeypatch, name, expected):
    """Verify that the correct inference runtime is selected."""

    if name is None:
        monkeypatch.delenv("INFERENCE_RUNTIME", raising=False)
    else:
        monkeypatch.setenv("INFERENCE_RUNTIME", name)

    runtime = create_runtime()

    assert type(runtime).__name__ == expected


def test_invalid_runtime(monkeypatch):
    """Verify that invalid runtime configurations are rejected."""

    monkeypatch.setenv("INFERENCE_RUNTIME", "typo")

    with pytest.raises(ValueError, match="INFERENCE_RUNTIME"):
        create_runtime()