"""FastAPI app for wake detection inference."""

from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException
from PIL import Image
import io

from api.inference import load_model, predict, get_status


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield


app = FastAPI(title="CPod — Wake Detection Service", lifespan=lifespan)


@app.post("/predict")
async def predict_endpoint(file: UploadFile = File(...)):
    if file.content_type not in ("image/jpeg", "image/png"):
        raise HTTPException(status_code=400, detail="Only JPEG and PNG images are accepted")

    contents = await file.read()
    image = Image.open(io.BytesIO(contents))
    result = predict(image)
    return result


@app.get("/health")
async def health():
    status = get_status()
    return {"status": "ok", **status}
