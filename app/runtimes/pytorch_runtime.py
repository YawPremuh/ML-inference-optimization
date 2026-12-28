import os

import torch
from torchvision.models import resnet18, ResNet18_Weights


from app.metrics import threads


def configure_threads():
    raw = os.getenv("TORCH_INTRA_THREADS")
    if raw is not None:
        if not raw.isascii() or not raw.isdecimal() or not 1 <= int(raw) <= 64:
            raise ValueError("TORCH_INTRA_THREADS must be an integer from 1 to 64")
        torch.set_num_threads(int(raw))
    threads.labels("intra").set(torch.get_num_threads())
    threads.labels("inter").set(torch.get_num_interop_threads())


class PyTorchRuntime:
    """PyTorch inference backend for ResNet-18."""

    def __init__(self):
        configure_threads()
        self.weights = ResNet18_Weights.DEFAULT
        self.model = resnet18(weights=self.weights)
        self.model.eval()

    @torch.inference_mode()
    def infer(self, batch: torch.Tensor) -> torch.Tensor:
        """Run inference and return raw logits."""
        return self.model(batch)
