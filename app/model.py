from time import perf_counter
import torch
from PIL import Image
from torchvision.models import ResNet18_Weights
from app.runtimes.base import InferenceRuntime


weights = ResNet18_Weights.DEFAULT
preprocess = weights.transforms()
categories = weights.meta["categories"]


def predict_image(
    image: Image.Image,
    runtime: InferenceRuntime,
    top_preds: int = 3,
    *,
    timings: dict[str, float] | None = None
):
    """Run image classification with optional performance metrics."""

    # Start preprocessing
    start = perf_counter()

    image = image.convert("RGB")

    input_tensor = preprocess(image)

    input_batch = input_tensor.unsqueeze(0)

    # End preprocessing
    prepared = perf_counter()

    # Run model inference
    logits = runtime.infer(input_batch)

    # End inference
    inferred = perf_counter()

    # Postprocessing
    probabilities = torch.softmax(logits[0], dim=0)

    top_probs, top_indices = torch.topk(probabilities, top_preds)

    predictions = []

    for probability, class_index in zip(top_probs, top_indices):
        predictions.append({
            "Class": categories[class_index.item()],
            "Confidence": round(probability.item() * 100, 2)
        })

    # Record performance metrics
    if timings is not None:

        end = perf_counter()

        timings.update(
            preprocess=(prepared - start) * 1000,
            inference=(inferred - prepared) * 1000,
            postprocess=(end - inferred) * 1000,
        )

    return predictions