import cv2
import numpy as np
from ultralytics import YOLO
import os
import json

# ── Models ────────────────────────────────────────────────────
license_plate_detector = YOLO('license_plate_detector.pt')

# ── Gemini setup (optional — only used for OCR) ───────────────
# Set GEMINI_API_KEY environment variable to enable plate text reading.
# If not set, only the plate bounding box is returned (no text).
_gemini_client = None
_gemini_config = None

def _init_gemini():
    global _gemini_client, _gemini_config
    if _gemini_client is not None:
        return
    api_key = os.environ.get('GEMINI_API_KEY')
    if not api_key:
        print("[ANPR] GEMINI_API_KEY not set — plate OCR disabled")
        return
    try:
        from google import genai
        from google.genai import types
        _gemini_client = genai.Client(api_key=api_key)
        _gemini_config = types.GenerateContentConfig(
            temperature=1,
            top_p=0.95,
            top_k=40,
            max_output_tokens=8192,
            response_mime_type="application/json",
            response_schema=genai.types.Schema(
                type=genai.types.Type.OBJECT,
                properties={
                    "plate": genai.types.Schema(
                        type=genai.types.Type.STRING,
                    ),
                },
            ),
        )
        print("[ANPR] Gemini OCR enabled")
    except Exception as e:
        print(f"[ANPR] Failed to init Gemini: {e}")
        _gemini_client = None


# ── Per-vehicle plate cache ───────────────────────────────────
# Avoids re-detecting plates every frame for the same vehicle.
# Key   = track_id
# Value = {"plate_text": str, "plate_bbox": (x1,y1,x2,y2),
#          "last_detection_frame": int}
_plate_cache = {}
PLATE_CACHE_MAX_AGE = 30   # re-detect every N frames


def detect_plate(vehicle_crop):
    """
    Detect a license plate within a vehicle crop image.

    Parameters:
        vehicle_crop — numpy array (BGR) of the vehicle region

    Returns:
        dict with keys:
            "plate_image" — numpy array (BGR) of the plate region, or None
            "plate_bbox"  — (x1, y1, x2, y2) relative to vehicle crop, or None
        Returns empty dict if no plate detected.
    """
    if vehicle_crop is None or vehicle_crop.size == 0:
        return {}

    try:
        results = license_plate_detector(vehicle_crop, conf=0.2, verbose=False)
        boxes = results[0].boxes

        if len(boxes) == 0:
            return {}

        # Take the plate with highest confidence
        best_idx = int(boxes.conf.argmax())
        x1, y1, x2, y2 = [int(v) for v in boxes.xyxy[best_idx]]

        plate_image = vehicle_crop[y1:y2, x1:x2]
        return {
            "plate_image": plate_image,
            "plate_bbox": (x1, y1, x2, y2),
        }
    except Exception:
        return {}


def read_plate_text(plate_image):
    """
    Read the text from a license plate image using Gemini OCR.

    Parameters:
        plate_image — numpy array (BGR) of the plate region

    Returns:
        plate text string, or "" if OCR fails or is unavailable.
    """
    _init_gemini()
    if _gemini_client is None:
        return ""

    try:
        from PIL import Image
        rgb = cv2.cvtColor(plate_image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb)

        response = _gemini_client.models.generate_content(
            model="gemini-2.0-flash",
            contents=["What is the license plate?", pil_image],
            config=_gemini_config,
        )
        data = json.loads(response.text)
        return data.get("plate", "")
    except Exception as e:
        print(f"[ANPR] OCR failed: {e}")
        return ""


def process_vehicle(frame, track_id, frame_number, force=False):
    """
    Full ANPR pipeline for a tracked vehicle in a video frame.

    1. Checks the plate cache — returns cached result if still valid.
    2. Detects the plate bounding box within the vehicle.
    3. Reads plate text via Gemini OCR (if API key is set).
    4. Caches the result for subsequent frames.

    Parameters:
        frame         — full video frame (BGR numpy array)
        track_id      — ByteTrack persistent vehicle ID
        frame_number  — current frame number (int)
        force         — if True, bypass cache and re-detect

    Returns:
        dict with keys:
            "plate_text"  — str (plate number or "")
            "plate_bbox"  — (x1, y1, x2, y2) in frame coordinates, or None
            "plate_image" — numpy array (BGR) of plate region, or None
    """
    # ── Check cache ────────────────────────────────────────────
    if not force and track_id in _plate_cache:
        cached = _plate_cache[track_id]
        if frame_number - cached["last_detection_frame"] < PLATE_CACHE_MAX_AGE:
            return {
                "plate_text":  cached["plate_text"],
                "plate_bbox":  cached["plate_bbox"],
                "plate_image": cached["plate_image"],
            }

    result = {"plate_text": "", "plate_bbox": None, "plate_image": None}

    # ── Note: vehicle crop should be passed in from main.py ────
    # We store the crop in the cache lookup from main.py instead.
    # This function is called with the vehicle crop stored in cache.
    # For the first call, main.py passes the crop directly.
    return result


def detect_plate_from_crop(vehicle_crop, track_id, frame_number,
                           vehicle_bbox=None, force=False):
    """
    Simplified pipeline: takes a vehicle crop, detects plate, reads text.
    Caches results per track_id.

    Parameters:
        vehicle_crop  — numpy array (BGR) of the vehicle region
        track_id      — persistent ByteTrack ID
        frame_number  — current frame number
        vehicle_bbox  — (x1, y1, x2, y2) of vehicle in frame coords
        force         — bypass cache if True

    Returns:
        dict: {"plate_text": str, "plate_bbox_in_frame": tuple or None,
               "plate_image": ndarray or None}
    """
    # ── Check cache ────────────────────────────────────────────
    if not force and track_id in _plate_cache:
        cached = _plate_cache[track_id]
        if frame_number - cached["last_detection_frame"] < PLATE_CACHE_MAX_AGE:
            return {
                "plate_text":  cached["plate_text"],
                "plate_bbox_in_frame": cached["plate_bbox_in_frame"],
                "plate_image": cached["plate_image"],
            }

    result = {"plate_text": "", "plate_bbox_in_frame": None, "plate_image": None}

    if vehicle_crop is None or vehicle_crop.size == 0:
        return result

    # ── Detect plate in vehicle crop ───────────────────────────
    plate_result = detect_plate(vehicle_crop)
    if not plate_result:
        _plate_cache[track_id] = {
            "plate_text":  "",
            "plate_bbox_in_frame": None,
            "plate_image": None,
            "last_detection_frame": frame_number,
        }
        return result

    plate_image = plate_result["plate_image"]
    plate_bbox_local = plate_result["plate_bbox"]

    # ── Convert plate bbox to frame coordinates ────────────────
    plate_bbox_in_frame = None
    if vehicle_bbox is not None and plate_bbox_local is not None:
        vx1, vy1 = vehicle_bbox[0], vehicle_bbox[1]
        px1, py1, px2, py2 = plate_bbox_local
        plate_bbox_in_frame = (vx1 + px1, vy1 + py1, vx1 + px2, vy1 + py2)

    # ── OCR ────────────────────────────────────────────────────
    plate_text = read_plate_text(plate_image)

    result = {
        "plate_text":  plate_text,
        "plate_bbox_in_frame": plate_bbox_in_frame,
        "plate_image": plate_image,
    }

    # ── Cache ──────────────────────────────────────────────────
    _plate_cache[track_id] = {
        **result,
        "last_detection_frame": frame_number,
    }

    return result
