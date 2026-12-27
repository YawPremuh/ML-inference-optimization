from pathlib import Path
import torch
import onnxruntime as ort


class ONNXRuntime:
    """ONNX Runtime inference backend for ResNet-18."""

    def __init__(self, model_path: str | Path):

        # Initialize ONNX Runtime inference session
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])

        # Retrieve model input and output names
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def infer(self, batch: torch.Tensor) -> torch.Tensor:
        """Run inference and return raw logits."""

        # Convert PyTorch tensor to NumPy array
        input_data = batch.detach().cpu().contiguous().numpy()

        # Execute ONNX inference
        outputs = self.session.run([self.output_name], {self.input_name: input_data})

        # Convert NumPy output back to PyTorch tensor
        return torch.from_numpy(outputs[0])