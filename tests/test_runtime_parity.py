from pathlib import Path
import pytest
import torch
from PIL import Image
from torchvision.models import ResNet18_Weights
from app.runtimes.onnx_runtime import ONNXRuntime
from app.runtimes.pytorch_runtime import PyTorchRuntime


IMAGES = [
    "ball.jpg",
    "car.jpeg",
    "dog.jpg",
    "dog2.jpg",
    "dog_bluejay.jpeg"
]


@pytest.fixture(scope="module")
def runtimes():
    """Initialize both inference runtimes once."""
    return PyTorchRuntime(), ONNXRuntime("models/resnet18.onnx")


@pytest.mark.parametrize(
    "names",
    [[name] for name in IMAGES] + [IMAGES],
    ids=IMAGES + ["batch-5"]
)
def test_runtime_parity(runtimes, names):
    """Verify numerical parity between PyTorch and ONNX Runtime."""

    pytorch, onnx = runtimes

    preprocess = ResNet18_Weights.DEFAULT.transforms()

    tensors = []

    # Preprocess input images
    for name in names:
        with Image.open(Path("images") / name) as image:
            tensors.append(preprocess(image.convert("RGB")))

    batch = torch.stack(tensors)
    expected = pytorch.infer(batch)
    actual = onnx.infer(batch)

    assert actual.shape == expected.shape == (len(names), 1000)

    # Check for NaN and infinity
    assert torch.isfinite(expected).all()
    assert torch.isfinite(actual).all()

    # Verify numerical accuracy
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)

    # Verify identical top-3 class predictions
    assert torch.equal(actual.topk(3).indices, expected.topk(3).indices)