import time

# ══════════════════════════════════════════════════════════════
#  speed.py
#  Handles:
#   1. Vehicle speed estimation from virtual detection lines
#   2. Overspeeding detection against vehicle class limits
#   3. Speed risk score calculation (Factor 1 of risk framework)
#
#  Called from main.py analysis_thread every frame per vehicle
# ══════════════════════════════════════════════════════════════


# ── Virtual detection lines ────────────────────────────────────
# Two horizontal lines drawn across the video frame.
# LINE_A is closer to the top of the frame.
# LINE_B is closer to the bottom.
# A vehicle's speed is measured by timing how long it takes
# to travel from LINE_A to LINE_B.
# Adjust these Y pixel values to sit within the road area
# of your specific video/camera angle.
LINE_A = 200   # pixels from top of frame
LINE_B = 400   # pixels from top of frame


# ── Real-world calibration ─────────────────────────────────────
# This converts pixel distance to real-world metres.
# PIXELS_BETWEEN_LINES: the pixel gap between your two lines
# REAL_WORLD_METRES: the actual real-world distance that gap
#                    represents — update this when you calibrate
#                    using Method 1 (lane width = 3.3m) or
#                    Method 3 (dash marking = 3.0m)
PIXELS_BETWEEN_LINES = LINE_B - LINE_A        # 200 px currently
REAL_WORLD_METRES    = 10.0                   # PLACEHOLDER — update after calibration
SCALE                = REAL_WORLD_METRES / PIXELS_BETWEEN_LINES  # metres per pixel


# ── Vehicle class speed limits (Ghana LI 2180) ────────────────
# Each vehicle type detected by YOLOv8 has a different legal
# speed limit on highways under Ghana's Road Traffic Regulations.
# These are the highway limits — update if deploying on a
# different road type (e.g. urban = 50, motorway = 100).
VEHICLE_SPEED_LIMITS = {
    "car":        90,   # Class B — private vehicles
    "motorcycle": 90,   # Class A — motorcycles
    "bus":        80,   # Class E — public service vehicles / trotros
    "truck":      70,   # Class C/D — heavy goods vehicles
}

# Fallback limit if the vehicle type is not in the dictionary
# (e.g. if YOLOv8 detects something unexpected)
DEFAULT_SPEED_LIMIT = 90


# ── How far over the limit triggers maximum risk score ─────────
# A vehicle 30 km/h or more over its limit scores the
# maximum speed risk score of 85 points (Mode 1: speed only)
# or 40 points (Mode 3: both behaviours detected)
MAX_EXCESS_KMH = 30


# ── Auto-calibration ──────────────────────────────────────────
# The first N centroid samples are used to estimate the road
# region, then LINE_A and LINE_B are set automatically.
# This avoids the need to hard-code pixel positions per video.
_CALIBRATION_SAMPLES = []       # list of cy values
_CALIBRATION_MIN     = 20       # samples needed before calibration
_CALIBRATION_DONE    = False    # becomes True once lines are set

# ── Per-frame speed estimation ──────────────────────────────
# Stores previous-frame centroid for each track_id so we can
# estimate speed from frame-to-frame displacement.
# Key   = track_id
# Value = {"cx": int, "cy": int, "time": float}
_prev_centroids = {}

# ── Per-vehicle crossing data ────────────────────────────────
# When a vehicle crosses LINE_A, we store the exact timestamp
# AND the actual Y position. When it crosses LINE_B we use
# the actual pixel distance traveled (not just the nominal
# line gap) for a more accurate speed estimate.
# Key   = track_id (the persistent ByteTrack ID)
# Value = {"time": timestamp, "y": y_position_at_crossing}
line_a_data = {}


# ══════════════════════════════════════════════════════════════
#  FUNCTION 1 — get_speed_limit
#  Returns the legal speed limit for a given vehicle type.
#  If the type is not recognised, returns the default limit.
# ══════════════════════════════════════════════════════════════
def get_speed_limit(vehicle_type):
    return VEHICLE_SPEED_LIMITS.get(vehicle_type.lower(), DEFAULT_SPEED_LIMIT)


# ══════════════════════════════════════════════════════════════
#  FUNCTION 2 — calculate_speed_score
#  Given a speed and a vehicle type, calculates the Factor 1
#  risk score using the agreed framework formula:
#
#    score = min(max_score, (excess / MAX_EXCESS_KMH) × max_score)
#
#  max_score is either:
#    85 — when only overspeeding is detected (Mode 1)
#    40 — when both overspeeding and overtaking detected (Mode 3)
#
#  The caller passes max_score depending on which mode applies.
#  This keeps the formula reusable for both modes.
# ══════════════════════════════════════════════════════════════
def calculate_speed_score(speed_kph, vehicle_type, max_score=85):
    limit  = get_speed_limit(vehicle_type)
    excess = speed_kph - limit

    # Not speeding — no score
    if excess <= 0:
        return 0

    # Proportional score — grows as excess grows, capped at max_score
    score = min(max_score, (excess / MAX_EXCESS_KMH) * max_score)
    return round(score, 1)


# ══════════════════════════════════════════════════════════════
#  FUNCTION 3 — update_speed
#  The main function called from main.py every frame.
#
#  Parameters:
#    track_id           — the ByteTrack persistent vehicle ID
#    cy                 — centroid Y position in pixels this frame
#    vehicle_type       — "car", "truck", "bus", or "motorcycle"
#    current_speed_store— shared dict {track_id: speed_kph}
#
#  Returns three values:
#    speed_kph     — latest known speed for this vehicle (float)
#    is_speeding   — True if vehicle exceeds its class limit (bool)
#    speed_score   — Factor 1 risk score 0–85 (float)
# ══════════════════════════════════════════════════════════════
def _calibrate_lines():
    """Set LINE_A and LINE_B from observed vehicle centroid Y positions."""
    global LINE_A, LINE_B, PIXELS_BETWEEN_LINES, SCALE, _CALIBRATION_DONE
    samples = _CALIBRATION_SAMPLES
    lo = sorted(samples)[len(samples) // 4]          # 25th percentile
    hi = sorted(samples)[3 * len(samples) // 4]       # 75th percentile
    road_centre = (lo + hi) // 2
    road_half   = max(hi - lo, 80) // 2               # at least 80 px span
    LINE_A = max(0, road_centre - road_half)
    LINE_B = min(1080, road_centre + road_half)
    PIXELS_BETWEEN_LINES = LINE_B - LINE_A
    if PIXELS_BETWEEN_LINES > 0:
        SCALE = REAL_WORLD_METRES / PIXELS_BETWEEN_LINES
    _CALIBRATION_DONE = True
    print(f"[Calibrate] Road Y range: {lo}–{hi}  →  LINE_A={LINE_A}  LINE_B={LINE_B}  scale={SCALE:.4f} m/px")


def update_speed(track_id, cx, cy, vehicle_type, current_speed_store):

    # ── Step 0: Auto-calibrate detection lines ─────────────────
    global _CALIBRATION_SAMPLES
    if not _CALIBRATION_DONE:
        _CALIBRATION_SAMPLES.append(cy)
        if len(_CALIBRATION_SAMPLES) >= _CALIBRATION_MIN:
            _calibrate_lines()

    # ── Step 1: Check if vehicle is crossing LINE_A ────────────
    if _CALIBRATION_DONE and abs(cy - LINE_A) < 8:
        line_a_data[track_id] = {"time": time.time(), "y": cy}

    # ── Step 2: Check if vehicle is crossing LINE_B ────────────
    elif _CALIBRATION_DONE and abs(cy - LINE_B) < 8:
        if track_id in line_a_data:
            entry  = line_a_data[track_id]
            elapsed = time.time() - entry["time"]

            if elapsed > 0:
                # Use actual pixel distance traveled (perspective correction)
                # instead of assuming nominal LINE_B-LINE_A gap
                actual_pixels = abs(cy - entry["y"])
                if actual_pixels > 0:
                    distance_metres   = (actual_pixels / PIXELS_BETWEEN_LINES) * REAL_WORLD_METRES
                    metres_per_second = distance_metres / elapsed
                    km_per_hour       = metres_per_second * 3.6
                    current_speed_store[track_id] = round(km_per_hour, 1)

            del line_a_data[track_id]

    # ── Step 3: Frame-delta speed estimation ───────────────────
    # Updates speed from frame-to-frame centroid displacement.
    # More responsive than line-crossing (works every frame).
    if _CALIBRATION_DONE:
        prev = _prev_centroids.get(track_id)
        if prev is not None and PIXELS_BETWEEN_LINES > 0:
            elapsed = time.time() - prev["time"]
            if 0 < elapsed < 2.0:
                dx = cx - prev["cx"]
                dy = cy - prev["cy"]
                dist_px = (dx*dx + dy*dy) ** 0.5
                dist_m = dist_px * SCALE
                speed = (dist_m / elapsed) * 3.6
                if 1.0 < speed < 300.0:
                    current_speed_store[track_id] = round(speed, 1)
        _prev_centroids[track_id] = {"cx": cx, "cy": cy, "time": time.time()}

    # ── Step 4: Get the latest known speed for this vehicle ────
    # If the vehicle has not crossed both lines yet, this
    # returns 0.0 (the default when the key is not in the dict)
    speed_kph = current_speed_store.get(track_id, 0.0)

    # ── Step 4: Get this vehicle's legal speed limit ───────────
    limit = get_speed_limit(vehicle_type)

    # ── Step 5: Determine if vehicle is speeding ───────────────
    is_speeding = speed_kph > limit

    # ── Step 6: Calculate the speed risk score ─────────────────
    # We pass max_score=85 here (Mode 1 — speed only).
    # main.py will call calculate_speed_score(max_score=40)
    # separately when Mode 3 applies (both behaviours detected).
    speed_score = calculate_speed_score(speed_kph, vehicle_type, max_score=85)

    # ── Step 7: Return all three values to main.py ─────────────
    return speed_kph, is_speeding, speed_score