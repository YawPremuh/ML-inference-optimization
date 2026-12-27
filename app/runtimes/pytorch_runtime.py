import torch
from torchvision.models import resnet18, ResNet18_Weights


class PyTorchRuntime:
    """PyTorch inference backend for ResNet-18."""

    def __init__(self):
        self.weights = ResNet18_Weights.DEFAULT
        self.model = resnet18(weights=self.weights)
        self.model.eval()

    @torch.inference_mode()
    def infer(self, batch: torch.Tensor) -> torch.Tensor:
        """Run inference and return raw logits."""
        return self.model(batch)