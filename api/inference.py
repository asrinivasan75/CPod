"""Model loading and prediction for the wake classifier."""

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train.model import build_model

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "best.pt")

_model = None
_device = None
_class_names = None
_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def _get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model():
    """Load the trained model once at startup."""
    global _model, _device, _class_names

    _device = _get_device()
    checkpoint = torch.load(MODEL_PATH, map_location=_device, weights_only=True)
    _class_names = checkpoint["class_names"]

    _model = build_model(num_classes=len(_class_names), freeze=False)
    _model.load_state_dict(checkpoint["model_state_dict"])
    _model.to(_device)
    _model.eval()

    return _model


def predict(image: Image.Image) -> dict:
    """Run inference on a PIL Image and return prediction dict."""
    if _model is None:
        raise RuntimeError("Model not loaded. Call load_model() first.")

    img_tensor = _transform(image.convert("RGB")).unsqueeze(0).to(_device)

    with torch.no_grad():
        logits = _model(img_tensor)
        probs = F.softmax(logits, dim=1)[0]

    pred_idx = probs.argmax().item()
    confidence = probs[pred_idx].item()
    wake_class = _class_names[pred_idx]
    confirmed = wake_class == "wake"

    if confidence >= 0.8:
        notes = "High-confidence wake pattern detected consistent with vessel underway"
    elif confidence >= 0.5:
        notes = "Possible wake pattern detected, moderate confidence — recommend additional verification"
    else:
        notes = "No clear wake pattern detected at this location"

    return {
        "confirmed": confirmed,
        "confidence": round(confidence, 4),
        "wake_class": wake_class,
        "notes": notes,
    }


def get_status() -> dict:
    """Return model status for health endpoint."""
    return {
        "model_loaded": _model is not None,
        "classes": _class_names or [],
        "device": str(_device) if _device else "not initialized",
    }
