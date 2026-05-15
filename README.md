# Real-Time Sign Language Translator

A beginner-friendly computer-vision project that recognises **5 hand signs** from a live webcam feed and displays the corresponding word on screen in real time.

---

## Signs Supported

| Key | Sign |
|-----|------|
| 1   | HELLO |
| 2   | YES |
| 3   | NO |
| 4   | THANK YOU |
| 5   | PLEASE |

---

## Project Structure

```
Sign Language Traslator/
│
├── dataset/                   # Created automatically during data collection
│   ├── hello/
│   ├── yes/
│   ├── no/
│   ├── thankyou/
│   └── please/
│
├── model/                     # Created automatically during training
│   ├── sign_model.h5
│   ├── class_names.txt
│   └── training_history.png
│
├── data_collection.py         # Stage 1 – collect webcam images
├── train_model.py             # Stage 2 – train the CNN
├── predict_realtime.py        # Stage 3 – live inference
├── check_dataset.py           # Utility – audit dataset counts
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> **Tip:** Use a virtual environment:
> ```bash
> python -m venv venv
> venv\Scripts\activate   # Windows
> pip install -r requirements.txt
> ```

---

### 2. Collect Data  (`data_collection.py`)

```bash
python data_collection.py
```

**Controls:**

| Key | Action |
|-----|--------|
| `1`–`5` | Select sign class |
| `SPACE` | Start / pause capture |
| `Q` | Quit |

- Aim for **300 images per class** for good accuracy.
- Vary your hand position, angle, and distance while capturing.
- The thumbnail in the bottom-right shows what is being saved.

---

### 3. Audit the Dataset (optional)

```bash
python check_dataset.py
```

---

### 4. Train the Model (`train_model.py`)

```bash
python train_model.py
```

- Training uses **data augmentation** (rotation, zoom, brightness shifts).
- **Class weights** compensate for imbalanced class sizes.
- **EarlyStopping** prevents overfitting.
- The best model is saved automatically to `model/sign_model.h5`.
- A training-history plot is saved to `model/training_history.png`.

Expected test accuracy: **≥ 90%** with 300 images/class.

---

### 5. Run Real-Time Prediction (`predict_realtime.py`)

```bash
python predict_realtime.py
```

| Key | Action |
|-----|--------|
| `Q` | Quit |
| `R` | Reset smoothing history |

**Features:**
- Confidence threshold: **70%** – only shows label when model is sure.
- **Majority-vote smoothing** over 15 frames eliminates flickering.
- Live confidence bar shown on-screen.
- FPS counter in the top-left corner.

---

## How It Works

```
Webcam frame
    │
    ▼
MediaPipe Hands
    │  detects landmarks
    ▼
Hand crop + square-pad
    │  64×64 RGB
    ▼
CNN model (TensorFlow/Keras)
    │  softmax output
    ▼
Confidence threshold (> 70%)
    │
    ▼
Majority-vote smoother (15 frames)
    │
    ▼
Display predicted word on screen
```

---

## Model Architecture

| Layer | Details |
|-------|---------|
| Conv2D × 2 | 32 filters, 3×3, ReLU, BatchNorm, MaxPool, Dropout 0.25 |
| Conv2D × 2 | 64 filters, 3×3, ReLU, BatchNorm, MaxPool, Dropout 0.25 |
| Conv2D × 1 | 128 filters, 3×3, ReLU, BatchNorm, MaxPool, Dropout 0.30 |
| Dense | 256 units, ReLU, L2 regularisation, BatchNorm, Dropout 0.50 |
| Output | 5 units, Softmax |

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Webcam not opening | Check no other app is using it |
| Low accuracy for a sign | Collect more varied images for that class |
| Flickering predictions | Increase `SMOOTH_WINDOW` in `predict_realtime.py` |
| Model not found error | Run `train_model.py` first |
| TF/MediaPipe conflict | Use the exact versions in `requirements.txt` |

---

## Tech Stack

- **Python 3.9+**
- **OpenCV** – webcam capture & display
- **MediaPipe** – real-time hand landmark detection
- **TensorFlow / Keras** – CNN model training & inference
- **scikit-learn** – train/val/test split & class-weight computation
