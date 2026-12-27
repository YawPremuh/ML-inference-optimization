import torch
from PIL import Image
from torchvision.models import ResNet18_Weights
from app.runtimes.base import InferenceRuntime
from app.runtimes.pytorch_runtime import PyTorchRuntime


weights = ResNet18_Weights.DEFAULT
preprocess = weights.transforms()
categories = weights.meta["categories"]
runtime: InferenceRuntime = PyTorchRuntime()


def predict_image(image: Image.Image, top_preds: int = 3):
    """Preprocess an image and return top predictions."""

    image = image.convert("RGB")

    input_tensor = preprocess(image)

    input_batch = input_tensor.unsqueeze(0)

    logits = runtime.infer(input_batch)

    probabilities = torch.softmax(logits[0], dim=0)

    top_probs, top_indices = torch.topk(probabilities, top_preds)

    predictions = []

    for probability, class_index in zip(top_probs, top_indices):
        predictions.append({
            "Class": categories[class_index.item()],
            "Confidence": round(probability.item() * 100, 2)
        })

    return predictions