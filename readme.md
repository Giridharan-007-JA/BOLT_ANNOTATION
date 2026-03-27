# ⚙️ BoltVision

A real-time bolt inspection system using YOLOv8 object detection. BoltVision lets you register machines with expected bolt counts, then inspects live camera feeds or uploaded images to detect missing bolts — flagging failures instantly.

---

## Features

- **Live camera inspection** — streams from any webcam, runs detection at a configurable interval
- **Dual-model detection** — runs `best.pt` (all classes) and `bests.pt` (missing-bolt specialist) simultaneously with cross-model NMS to eliminate duplicate detections
- **Image upload detection** — single-image bolt count verification
- **Machine registry** — save machines with their expected bolt counts and preferred model
- **Bounding box overlay** — bolt boxes in cyan, missing-bolt (`no_bolt`) detections in red
- **Session stats** — pass/fail counts and pass rate tracked live
- **Detection log** — timestamped history of every inspection result

---

## Project Structure

```
boltvision/
├── app.py                  # Flask backend
├── requirements.txt
├── database.db             # Auto-created on first run (SQLite)
├── models/
│   ├── best.pt             # YOLOv8 model — all classes
│   └── bests.pt            # YOLOv8 model — no_bolt class only
├── uploads/                # Temp storage for uploaded/captured frames
└── templates/
    ├── index.html          # Home page
    ├── annotate.html       # Machine setup / annotation
    ├── detect.html         # Image upload detection
    └── live.html           # Live camera inspection
```

---

## Setup

### 1. Clone the repo

```bash
git clone https://github.com/yourname/boltvision.git
cd boltvision
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add your YOLO models

Place your trained model files in the `models/` directory:

```
models/
├── best.pt      # detects bolts and all other classes
└── bests.pt     # detects no_bolt class only
```

> Both models must be YOLOv8 `.pt` format. Only `best.pt` is required to run; `bests.pt` is optional but recommended for higher missing-bolt recall in `all` mode.

### 5. Run the app

```bash
python app.py
```

The server starts at **http://localhost:5001**

---

## Detection Modes

| Mode | Models Used | Best For |
|------|-------------|----------|
| `all` *(default)* | `best.pt` + `bests.pt` + NMS | Maximum accuracy — recommended for live inspection |
| `best` | `best.pt` only | Fast single-pass detection, all classes |
| `bests` | `bests.pt` only | Focused missing-bolt inspection only |

In `all` mode the backend merges detections from both models and applies cross-model Non-Maximum Suppression (NMS) so overlapping duplicate boxes from the two models are removed. The most confident detection wins.

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Home page |
| `GET` | `/live` | Live camera page |
| `GET` | `/detect-page` | Image upload detection page |
| `GET` | `/annotate` | Machine setup page |
| `GET` | `/machines` | List all registered machines |
| `POST` | `/save-machine` | Register or update a machine |
| `POST` | `/detect-machine` | Run detection on an uploaded image |
| `POST` | `/detect-live` | Run detection on a live camera frame |
| `GET` | `/available-models` | List available model names |

### POST `/detect-live` — request body (multipart/form-data)

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `image` | file | ✅ | JPEG frame from the camera |
| `machine` | string | ✅ | Registered machine name |
| `model` | string | — | `all` / `best` / `bests` (default: `all`) |
| `iou_threshold` | float | — | NMS IoU threshold, 0.1–0.95 (default: `0.5`) |

### Response (JSON)

```json
{
  "ok": true,
  "message": "✅ All Bolts Present — Found 6",
  "detected": 6,
  "expected": 6,
  "model_used": "all (best + bests) with NMS",
  "boxes": [
    { "x1": 0.12, "y1": 0.34, "x2": 0.21, "y2": 0.45, "conf": 0.91, "label": "bolt" }
  ]
}
```

---

## Usage

### Register a machine

1. Go to **Annotate** (`/annotate`)
2. Upload a reference image of the machine
3. Enter the machine name and expected bolt count
4. Choose the preferred detection model
5. Click **Save Machine**

### Live inspection

1. Go to **Live Camera** (`/live`)
2. Select a registered machine from the dropdown
3. Choose a model mode (`all` is recommended)
4. Set the detection interval (0.3s – 4.0s)
5. Click **▶ Start Camera**

### Single image detection

1. Go to **Detect** (`/detect-page`)
2. Select a machine and upload an image
3. Click **Detect** — results and bounding boxes are shown immediately

---

## Requirements

- Python 3.8+
- Webcam (for live mode)
- Trained YOLOv8 model(s) in `models/`

---

## License

MIT