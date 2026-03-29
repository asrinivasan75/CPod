# CPod — Confirmation through Pattern-based Observation and Detection

A wake detection inference service that classifies ship wake imagery to confirm vessel presence. Built on EfficientNet-B0 fine-tuned on the [SWIM dataset](https://www.kaggle.com/datasets/lilitopia/swimship-wake-imagery-mass).

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Data Preparation

Requires Kaggle API credentials at `~/.kaggle/kaggle.json`.

```bash
kaggle datasets download -d lilitopia/swimship-wake-imagery-mass -p data/raw --unzip
python data_prep.py
```

This subsamples ~1,500 images (1,100 wake + 400 no_wake) into `data/subset/` and deletes the raw data.

## Training

```bash
python train/train.py
```

Trains EfficientNet-B0 with frozen backbone (last 2 blocks unfrozen), early stopping (patience=3), and saves the best checkpoint to `models/best.pt`. Training curves are exported to `outputs/training_curves.png`.

## Inference API

```bash
uvicorn api.main:app --port 8001
```

### Endpoints

**POST /predict** — Upload an image for wake classification:

```bash
curl -X POST http://localhost:8001/predict \
  -F "file=@test_image.jpg"
```

Response:
```json
{
  "confirmed": true,
  "confidence": 0.94,
  "wake_class": "wake",
  "notes": "High-confidence wake pattern detected consistent with vessel underway"
}
```

**GET /health** — Service health check:

```bash
curl http://localhost:8001/health
```

## Project Structure

```
├── data_prep.py          # Dataset subsampling script
├── train/
│   ├── dataset.py        # PyTorch Dataset + transforms
│   ├── model.py          # EfficientNet-B0 model definition
│   └── train.py          # Training loop with early stopping
├── api/
│   ├── main.py           # FastAPI application
│   └── inference.py      # Model loading + prediction
├── models/               # Saved checkpoints
├── outputs/              # Training curves
├── data/subset/          # Subsampled dataset
├── requirements.txt
└── .gitignore
```
