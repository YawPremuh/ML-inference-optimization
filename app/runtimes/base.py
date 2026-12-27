from typing import Protocol

import torch


class InferenceRuntime(Protocol):
    """Common interface for inference backends."""

    def infer(self, batch: torch.Tensor) -> torch.Tensor:
        """
        Execute inference on a preprocessed input batch.

        Args:
            batch: Input tensor of shape (N, 3, 224, 224).

        Returns:
            Raw model logits of shape (N, 1000).
        """
        ...