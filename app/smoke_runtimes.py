"""Verify both packaged backends using a deterministic CPU input."""
import os

import torch

from app.runtimes.factory import create_runtime


def main():
    batch = torch.linspace(-1, 1, 3 * 224 * 224).reshape(1, 3, 224, 224)
    results = []
    for name in ("pytorch", "onnx"):
        os.environ["INFERENCE_RUNTIME"] = name
        logits = create_runtime().infer(batch)
        if logits.shape != (1, 1000) or not torch.isfinite(logits).all():
            raise RuntimeError(f"Invalid {name} output")
        results.append(logits)
    torch.testing.assert_close(results[0], results[1], rtol=1e-4, atol=1e-4)
    print("PyTorch and ONNX Runtime output parity passed")


if __name__ == "__main__":
    main()
