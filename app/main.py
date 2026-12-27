from io import BytesIO
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from PIL import Image
from app.lifecycle import lifespan
from app.model import predict_image

app = FastAPI(
    lifespan=lifespan,
    title="ML Inference Optimization & Serving Platform",
    description="ResNet18 inference API for ML systems performance experiments.",
)


@app.get("/")
def root():
    return {
        "message": "ML Inference Optimization & Serving Platform"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


@app.post("/predict")
async def predict(
    request: Request,
    file: UploadFile = File(...)
):

    if file.content_type is None or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Error: Uploaded file must be an image."
        )

    try:
        contents = await file.read()

        image = Image.open(BytesIO(contents))

        predictions = predict_image(
            image,
            request.app.state.runtime
        )

        return {
            "filename": file.filename,
            "predictions": predictions
        }

    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=f"Error: Image file could not be processed: {error}"
        )