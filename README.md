# VisionScan — YOLO Object Detection App

A full-stack object detection web app using **YOLOv8** (Ultralytics) on the backend (FastAPI) and a clean HTML/CSS/JS frontend.

## Features
- 📷 **Image upload** — drag-and-drop or browse; annotated result returned instantly
- 🎬 **Video upload** — processes up to 120 frames, shows first annotated frame + full summary
- 📹 **Webcam capture** — snapshot-and-detect from your live camera
- 🎛️ Adjustable confidence threshold per mode
- 80 COCO classes out of the box (person, car, dog, chair, …)

---

## Project Structure

```
yolo-detector/
├── backend/
│   ├── main.py            ← FastAPI app + YOLO inference
│   └── requirements.txt
├── frontend/
│   └── index.html         ← Single-file UI (no build step)
├── uploads/               ← Temp video storage (auto-cleaned)
└── README.md
```

---

## Quick Start

### 1 — Prerequisites
- Python 3.10+
- pip

### 2 — Install dependencies
```bash
cd backend
pip install -r requirements.txt
```
> YOLOv8n weights (~6 MB) download automatically on first run.

### 3 — Run the server
```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### 4 — Open the app
Visit **http://localhost:8000** in your browser.

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Health check |
| POST | `/detect/image` | Upload image file; returns annotated JPEG + detections |
| POST | `/detect/video` | Upload video file; returns per-frame detections + preview |
| POST | `/detect/base64` | JSON body with base64 image (webcam); returns detections |

### Example — cURL image detection
```bash
curl -X POST "http://localhost:8000/detect/image?conf=0.3" \
  -F "file=@photo.jpg" | python -m json.tool
```

### Example — Python client
```python
import requests

with open("photo.jpg", "rb") as f:
    r = requests.post(
        "http://localhost:8000/detect/image",
        files={"file": f},
        params={"conf": 0.3}
    )
print(r.json()["summary"])
# {'person': 2, 'car': 1}
```

---

## Switching Models

Edit `backend/main.py` line:
```python
model = YOLO("yolov8n.pt")   # n=nano, s=small, m=medium, l=large, x=xlarge
```
Larger models are more accurate but slower. `yolov8s.pt` is a good balanced upgrade.

---

## Deployment Tips

### Docker
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY backend/requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 8000
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Nginx (serve frontend separately)
If you prefer to serve the frontend from Nginx and the API from a separate origin, update the `API` constant in `frontend/index.html`:
```js
const API = "https://your-api-domain.com";
```

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `ModuleNotFoundError: ultralytics` | Run `pip install -r requirements.txt` |
| Camera not working | Serve over HTTPS or `localhost` (browser security requirement) |
| Video too slow | Reduce `max_frames` in `main.py` or use a smaller YOLO model |
| Port in use | Change `--port 8000` to another port and update `const API` in HTML |
