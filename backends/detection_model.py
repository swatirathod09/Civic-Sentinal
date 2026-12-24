"""
Civic Sentinel - AI Detection Module
--------------------------------------
Wraps a YOLOv11 model (via the `ultralytics` package) trained on two
classes: `pothole` and `garbage`.

WHY A DEMO MODE EXISTS:
Training/hosting a real YOLOv11 model needs GPU + the dataset (see
/datasets/README.md). So this module supports two modes:

  1. REAL MODE  -> if ml/weights/best.pt exists, it is loaded with
                   ultralytics.YOLO and used for real inference.
  2. DEMO MODE  -> if no weights are found, a lightweight OpenCV
                   heuristic (color/texture based) simulates a
                   detector so the *entire product* (UI, API, DB,
                   dashboards, severity logic) can be demoed end to
                   end without a trained model. Swap in best.pt and
                   everything downstream keeps working unchanged.

Both modes return the exact same JSON contract, so the rest of the
application never needs to know which mode is active.
"""

import os
import random
import json
import cv2
import numpy as np
import requests

WEIGHTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "weights", "best.pt")
CLASS_NAMES = ["pothole", "garbage"]

# 1-2 line human-readable description templates per class + severity
DESCRIPTIONS = {
    "pothole": {
        "High":   "Large, deep pothole detected covering a major portion of the road surface. Poses an immediate risk to vehicles.",
        "Medium": "Moderate-sized pothole detected on the road. May cause discomfort or minor damage to vehicles.",
        "Low":    "Small pothole/road surface crack detected. Low immediate risk but should be monitored.",
    },
    "garbage": {
        "High":   "Large accumulation of garbage/waste detected, likely overflowing and posing a sanitation and health hazard.",
        "Medium": "Moderate garbage pile detected on the roadside, needs scheduled cleanup.",
        "Low":    "Small amount of litter/waste detected in the area.",
    },
    "none": {
        "Low": "No civic issue (pothole or garbage) confidently detected in the uploaded image.",
    },
}

RECOMMENDED_MEASURES = {
    "pothole": {
        "High": [
            "Immediately barricade the pothole and warn approaching traffic.",
            "Arrange urgent road inspection and temporary filling.",
            "Permanently repair the pothole with suitable asphalt and compact the surface.",
            "Inspect drainage and nearby road damage to prevent recurrence.",
        ],
        "Medium": [
            "Place visible warning signs around the pothole.",
            "Schedule repair during the next available road-maintenance window.",
            "Fill and compact the damaged area, then check the surface after repair.",
        ],
        "Low": [
            "Mark the location for routine road inspection.",
            "Monitor the crack and repair it before it expands.",
            "Keep the area clear of loose debris.",
        ],
    },
    "garbage": {
        "High": [
            "Restrict access to the waste area and warn nearby residents.",
            "Arrange immediate waste removal with appropriate protective equipment.",
            "Clean and disinfect the area after collection.",
            "Inspect for illegal dumping and add frequent collection where required.",
        ],
        "Medium": [
            "Schedule waste collection at the earliest available time.",
            "Collect and segregate the waste safely.",
            "Clean the surrounding area and place a suitable bin nearby.",
        ],
        "Low": [
            "Arrange routine litter pickup.",
            "Remove loose waste and inspect the area for recurring dumping.",
            "Add or relocate a public waste bin if needed.",
        ],
    },
    "none": {
        "Low": [
            "Recheck the image if the civic issue is still visible.",
            "Provide a clearer photo from a closer angle.",
            "Submit a manual complaint if the issue is not detected.",
        ],
    },
}

GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_API_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEMINI_MODEL}:generateContent"
)

_yolo_model = None
_mode = "demo"


def _try_load_model():
    """Attempt to load a real YOLOv11 model. Falls back silently to demo mode."""
    global _yolo_model, _mode
    if os.path.exists(WEIGHTS_PATH):
        try:
            from ultralytics import YOLO
            _yolo_model = YOLO(WEIGHTS_PATH)
            _mode = "real"
        except Exception as e:
            print(f"[detection.py] Could not load YOLOv11 weights, using DEMO mode. Reason: {e}")
            _mode = "demo"
    else:
        _mode = "demo"


_try_load_model()


def get_mode():
    return _mode


def compute_severity(class_name, confidence, bbox_area_ratio):
    """
    Rule-based severity scoring combining:
      - class-specific base risk
      - how much of the frame the detected object covers (bbox_area_ratio, 0-1)
      - model confidence

    Returns one of: Low / Medium / High
    """
    if class_name == "none":
        return "Low"

    # weight area coverage heavily -> a big pothole/garbage pile is more urgent
    score = (bbox_area_ratio * 0.6) + (confidence / 100 * 0.4)

    if class_name == "pothole":
        score += 0.05  # potholes get a slight safety-priority bump

    if score >= 0.55:
        return "High"
    elif score >= 0.28:
        return "Medium"
    return "Low"


def _run_real_inference(image_path):
    results = _yolo_model(image_path, imgsz=640, conf=0.25, iou=0.5, augment=True, verbose=False)[0]
    if len(results.boxes) == 0:
        return "none", 0.0, 0.0

    # take highest-confidence detection
    best_idx = int(results.boxes.conf.argmax())
    conf = float(results.boxes.conf[best_idx]) * 100
    cls_id = int(results.boxes.cls[best_idx])
    class_name = results.names.get(cls_id, "none")

    img_h, img_w = results.orig_shape
    x1, y1, x2, y2 = results.boxes.xyxy[best_idx].tolist()
    box_area = max(0, (x2 - x1)) * max(0, (y2 - y1))
    bbox_area_ratio = min(1.0, box_area / (img_w * img_h))

    return class_name, conf, bbox_area_ratio


def _run_demo_inference(image_path):
    """
    Heuristic stand-in detector used only when no trained weights are
    present. Uses simple colour/texture cues:
      - Garbage: high colour variance / saturation clusters (mixed waste)
      - Pothole: dark, low-saturation irregular blobs on a grey road

    This is NOT a real detector -- it exists purely so the product can
    be demoed without a GPU/training run. It is clearly labeled in the
    API response via `"mode": "demo"`.
    """
    img = cv2.imread(image_path)
    if img is None:
        return "none", 0.0, 0.0

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, w = img.shape[:2]
    total_px = h * w

    # dark, low-saturation regions -> pothole-like (wet/shadowed asphalt)
    dark_mask = cv2.inRange(hsv, (0, 0, 0), (180, 80, 90))
    dark_ratio = cv2.countNonZero(dark_mask) / total_px

    # highly saturated / colour-varied regions -> garbage-like
    sat_mask = cv2.inRange(hsv, (0, 90, 60), (180, 255, 255))
    sat_ratio = cv2.countNonZero(sat_mask) / total_px

    if max(dark_ratio, sat_ratio) < 0.03:
        return "none", round(random.uniform(20, 35), 1), 0.0

    if dark_ratio >= sat_ratio:
        conf = min(97, 55 + dark_ratio * 120)
        return "pothole", round(conf, 1), round(min(dark_ratio * 1.4, 0.95), 3)
    else:
        conf = min(97, 55 + sat_ratio * 120)
        return "garbage", round(conf, 1), round(min(sat_ratio * 1.4, 0.95), 3)


def _local_recommended_measures(class_name, severity):
    measures_table = RECOMMENDED_MEASURES.get(class_name, RECOMMENDED_MEASURES["none"])
    return measures_table.get(severity, measures_table["Low"])


def _generate_gemini_measures(class_name, severity, confidence, bbox_area_ratio, location_context):
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return _local_recommended_measures(class_name, severity), "local"

    prompt = (
        "You are a civic-maintenance advisor. Return only a JSON array of 3 to 5 "
        "short, actionable measures. Do not add headings, explanations, or markdown. "
        "Prioritize public safety, urgency, responsible department action, and "
        "preventing recurrence. "
        f"Issue type: {class_name}. Severity: {severity}. "
        f"Detection confidence: {confidence:.1f}%. "
        f"Image coverage: {bbox_area_ratio * 100:.1f}%. "
        f"Location context: {location_context or 'not provided'}."
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 512,
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "ARRAY",
                "items": {"type": "STRING"},
            },
        },
    }

    try:
        response = requests.post(
            GEMINI_API_URL,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
            },
            json=payload,
            timeout=15,
        )
        response.raise_for_status()
        response_payload = response.json()
        text = response_payload["candidates"][0]["content"]["parts"][0]["text"]
        measures = json.loads(text)
        if (
            not isinstance(measures, list)
            or not 3 <= len(measures) <= 5
            or any(not isinstance(measure, str) or not measure.strip() for measure in measures)
        ):
            raise ValueError("Gemini returned an invalid measures list")
        return [measure.strip() for measure in measures], "gemini"
    except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as exc:
        print(f"[Gemini] Could not generate measures, using local fallback. Reason: {exc}")
        return _local_recommended_measures(class_name, severity), "local"


def detect_issue(image_path, location_context=None):
    """
    Main entry point used by the Flask API.

    Returns dict:
    {
        "issue_type": "pothole" | "garbage" | "none",
        "confidence": float (0-100),
        "bbox_area_ratio": float (0-1),
        "severity": "Low" | "Medium" | "High",
        "description": "1-2 line auto description",
        "mode": "real" | "demo"
    }
    """
    if _mode == "real":
        class_name, conf, area_ratio = _run_real_inference(image_path)
    else:
        class_name, conf, area_ratio = _run_demo_inference(image_path)

    severity = compute_severity(class_name, conf, area_ratio)
    desc_table = DESCRIPTIONS.get(class_name, DESCRIPTIONS["none"])
    description = desc_table.get(severity, list(desc_table.values())[0])
    recommended_measures, measure_source = _generate_gemini_measures(
        class_name,
        severity,
        conf,
        area_ratio,
        location_context,
    )

    return {
        "issue_type": class_name,
        "confidence": round(conf, 1),
        "bbox_area_ratio": round(area_ratio, 3),
        "severity": severity,
        "description": description,
        "recommended_measures": recommended_measures,
        "measure_source": measure_source,
        "mode": _mode,
    }
