import os
import io
import cv2
import uuid
import base64
import numpy as np
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, FileResponse
from PIL import Image
from ultralytics import YOLO

# ── App setup ─────────────────────────────────────────────────────────────────
app = FastAPI(title="YOLO Object Detection API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static frontend files
FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
UPLOADS_DIR = Path(__file__).parent.parent / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

# ── Load YOLO model ────────────────────────────────────────────────────────────
print("Loading YOLOv8 model...")
model = YOLO("yolov8n.pt")   # downloads automatically on first run (~6 MB)
print("Model loaded ✓")

# COCO class names with colour mapping for rendering
COCO_CLASSES = model.names   # dict {int: str}

def random_colour(class_id: int) -> tuple[int, int, int]:
    """Deterministic colour per class so the same class is always the same colour."""
    np.random.seed(class_id * 17 + 42)
    return tuple(int(x) for x in np.random.randint(50, 230, 3))


def run_detection(image: np.ndarray, conf_threshold: float = 0.25) -> dict:
    """Run YOLO on a BGR numpy image and return results dict."""
    results = model(image, conf=conf_threshold)[0]

    detections = []
    annotated = image.copy()

    for box in results.boxes:
        cls_id   = int(box.cls[0])
        conf     = float(box.conf[0])
        class_name = COCO_CLASSES.get(cls_id, f"class_{cls_id}")
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        colour = random_colour(cls_id)

        # Draw box + label
        cv2.rectangle(annotated, (x1, y1), (x2, y2), colour, 2)
        label = f"{class_name} {conf:.0%}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(annotated, (x1, y1 - th - 8), (x1 + tw + 4, y1), colour, -1)
        cv2.putText(annotated, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        detections.append({
            "class_id":   cls_id,
            "class_name": class_name,
            "confidence": round(conf, 4),
            "bbox":       {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
        })

    # Encode annotated image to base64 PNG
    _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
    b64_img = base64.b64encode(buf).decode()

    # Summary counts
    summary: dict[str, int] = {}
    for d in detections:
        summary[d["class_name"]] = summary.get(d["class_name"], 0) + 1

    return {
        "total_detections": len(detections),
        "detections":        detections,
        "summary":           summary,
        "annotated_image":   f"data:image/jpeg;base64,{b64_img}",
    }


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def root():
    return FileResponse(str(FRONTEND_DIR / "index.html"))


@app.get("/health")
async def health():
    return {"status": "ok", "model": "yolov8n"}


@app.post("/detect/image")
async def detect_image(
    file: UploadFile = File(...),
    conf: float = 0.25,
):
    """Detect objects in an uploaded image (JPEG / PNG / WEBP / BMP)."""
    if not file.content_type.startswith("image/"):
        raise HTTPException(400, "File must be an image.")

    data = await file.read()
    arr  = np.frombuffer(data, np.uint8)
    img  = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Could not decode image.")

    result = run_detection(img, conf_threshold=conf)
    result["filename"] = file.filename
    return JSONResponse(result)


@app.post("/detect/video")
async def detect_video(
    file: UploadFile = File(...),
    conf: float = 0.25,
    max_frames: int = 120,   # cap for demo; remove in production
):
    """Detect objects in an uploaded video. Returns per-frame detections + a
    base64-encoded preview of the first annotated frame."""
    if not file.content_type.startswith("video/"):
        raise HTTPException(400, "File must be a video.")

    # Save temp file because OpenCV needs a path
    tmp_path = UPLOADS_DIR / f"{uuid.uuid4()}{Path(file.filename).suffix}"
    try:
        with open(tmp_path, "wb") as f:
            f.write(await file.read())

        cap = cv2.VideoCapture(str(tmp_path))
        if not cap.isOpened():
            raise HTTPException(400, "Could not open video.")

        fps          = cap.get(cv2.CAP_PROP_FPS) or 25
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frames_read  = 0
        all_detections: list[dict] = []
        preview_b64: Optional[str] = None
        global_summary: dict[str, int] = {}

        while frames_read < min(total_frames, max_frames):
            ok, frame = cap.read()
            if not ok:
                break

            frame_result = run_detection(frame, conf_threshold=conf)

            if frames_read == 0:
                preview_b64 = frame_result["annotated_image"]

            for d in frame_result["detections"]:
                d["frame"] = frames_read
                all_detections.append(d)
                global_summary[d["class_name"]] = global_summary.get(d["class_name"], 0) + 1

            frames_read += 1

        cap.release()

        return JSONResponse({
            "filename":        file.filename,
            "frames_processed": frames_read,
            "fps":             fps,
            "total_detections": len(all_detections),
            "summary":         global_summary,
            "detections":      all_detections,
            "preview_frame":   preview_b64,
        })
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


@app.post("/detect/base64")
async def detect_base64(payload: dict):
    """Detect objects in a base64-encoded image (used for webcam snapshots).
    Body: { "image": "data:image/jpeg;base64,..." , "conf": 0.25 }
    """
    b64_data = payload.get("image", "")
    conf     = float(payload.get("conf", 0.25))

    if "," in b64_data:
        b64_data = b64_data.split(",", 1)[1]

    try:
        img_bytes = base64.b64decode(b64_data)
    except Exception:
        raise HTTPException(400, "Invalid base64 data.")

    arr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Could not decode image.")

    result = run_detection(img, conf_threshold=conf)
    return JSONResponse(result)
