import os
from pathlib import Path
from app.runtimes.base import InferenceRuntime


def create_runtime() -> InferenceRuntime:
    """Create the inference backend based on configuration."""

    name = os.getenv("INFERENCE_RUNTIME", "pytorch").strip().lower()

    if name == "pytorch":
        from app.runtimes.pytorch_runtime import PyTorchRuntime

        return PyTorchRuntime()

    if name == "onnx":
        from app.runtimes.onnx_runtime import ONNXRuntime

        root = Path(__file__).resolve().parents[2]
        model_path = root / "models" / "resnet18.onnx"

        return ONNXRuntime(model_path)

    raise ValueError(f"Invalid INFERENCE_RUNTIME={name!r}. Use pytorch or onnx.")