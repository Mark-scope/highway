# overtaking.py

# Lane-aware overtaking detection using simple k-means clustering.
# Learns two lane X positions from observed vehicle centroids.
# A vehicle is overtaking when it switches from its baseline lane to the other.

# ── Road configuration ──────────────────────────────────────
# ROAD_DIRECTION tells main.py whether a lane switch is inherently dangerous:
#   "one_way" — all traffic same direction, lane changes can be safe overtakes
#   "two_way" — oncoming traffic in the other lane, any switch is a violation
ROAD_DIRECTION = "one_way"

# The pedestrian walkway boundary is auto-learned by tracking the maximum X
# position ever observed from any vehicle, then adding a margin.
# Any vehicle whose centroid exceeds this boundary is flagged as a violation.
_PEDESTRIAN_MAX_X = 0
_PEDESTRIAN_BOUNDARY = None
_PEDESTRIAN_MARGIN = 50
_PEDESTRIAN_MIN_SAMPLES = 30

# ── Lane learning ───────────────────────────────────────────
_LANE_SAMPLES = []           # X centroids collected across all vehicles
_LANE_CALIBRATION_MIN = 30   # samples needed before lane detection activates
_LANE_CALIBRATION_DONE = False
_LANE_CENTER_1 = None        # right-most vehicle lane
_LANE_CENTER_2 = None        # left-most vehicle lane
_LANE_THRESHOLD = None       # decision boundary between both lanes

# ── Per-vehicle state ───────────────────────────────────────
_state = {}

_CLEANUP_INTERVAL = 300
_last_cleanup_frame = 0

frame_count = 0


# ── 2-means clustering for lane positions ───────────────────
def _kmeans_2(data):
    if len(data) < 2:
        return min(data), max(data)
    m1, m2 = min(data), max(data)
    if m1 == m2:
        return m1, m1 + 1
    for _ in range(30):
        c1 = [x for x in data if abs(x - m1) <= abs(x - m2)]
        c2 = [x for x in data if abs(x - m1) > abs(x - m2)]
        if c1: m1_new = sum(c1) / len(c1)
        else:  m1_new = m1
        if c2: m2_new = sum(c2) / len(c2)
        else:  m2_new = m2
        if abs(m1_new - m1) < 0.5 and abs(m2_new - m2) < 0.5:
            break
        m1, m2 = m1_new, m2_new
    if m1 < m2:
        m1, m2 = m2, m1
    return m1, m2


def _calibrate_lanes():
    global _LANE_CENTER_1, _LANE_CENTER_2, _LANE_THRESHOLD, _LANE_CALIBRATION_DONE
    m1, m2 = _kmeans_2(_LANE_SAMPLES)
    _LANE_CENTER_1 = m1
    _LANE_CENTER_2 = m2
    _LANE_THRESHOLD = (m1 + m2) / 2
    _LANE_CALIBRATION_DONE = True
    print(f"[Overtaking] Lanes calibrated — "
          f"L1={m1:.0f}  L2={m2:.0f}  threshold={_LANE_THRESHOLD:.0f}")


def assign_lane(cx):
    if _LANE_THRESHOLD is None:
        return 1
    return 1 if cx >= _LANE_THRESHOLD else 2


def _cleanup_state():
    global _last_cleanup_frame
    for tid in list(_state.keys()):
        if _state[tid].get("stable_count", 0) > _CLEANUP_INTERVAL:
            del _state[tid]
    _last_cleanup_frame = frame_count


# ══════════════════════════════════════════════════════════════
#  update_overtaking — called every frame per vehicle
# ══════════════════════════════════════════════════════════════
def update_overtaking(track_id, cx, history):
    global frame_count, _LANE_SAMPLES, _PEDESTRIAN_MAX_X, _PEDESTRIAN_BOUNDARY

    result = {
        "is_overtaking": False,
        "overtake_type": "",
        "pedestrian_violation": False,
    }

    # ── Track pedestrian boundary ────────────────────────────
    if cx > _PEDESTRIAN_MAX_X:
        _PEDESTRIAN_MAX_X = cx
    if _PEDESTRIAN_BOUNDARY is None:
        if len(_LANE_SAMPLES) >= _PEDESTRIAN_MIN_SAMPLES:
            _PEDESTRIAN_BOUNDARY = _PEDESTRIAN_MAX_X + _PEDESTRIAN_MARGIN
            print(f"[Overtaking] Pedestrian boundary set at X={_PEDESTRIAN_BOUNDARY:.0f}")
    else:
        if cx > _PEDESTRIAN_BOUNDARY:
            result["pedestrian_violation"] = True

    # ── Feed X samples for lane calibration ──────────────────
    if not _LANE_CALIBRATION_DONE:
        _LANE_SAMPLES.append(cx)
        if len(_LANE_SAMPLES) >= _LANE_CALIBRATION_MIN:
            _calibrate_lanes()
        return result

    if _LANE_THRESHOLD is None:
        return result

    current_lane = assign_lane(cx)

    # ── Initialise state for new vehicle ─────────────────────
    if track_id not in _state:
        _state[track_id] = {
            "baseline_lane": current_lane,
            "current_lane": current_lane,
            "switched": False,
            "returned": False,
            "stable_count": 0,
        }
        return result

    state = _state[track_id]
    prev_lane = state["current_lane"]
    state["current_lane"] = current_lane

    # ── Detect lane switch ──────────────────────────────────
    if current_lane != prev_lane:
        state["stable_count"] = 0
        if current_lane != state["baseline_lane"]:
            state["switched"] = True
        elif state["switched"] and current_lane == state["baseline_lane"]:
            state["returned"] = True
    else:
        state["stable_count"] += 1

    # ── Build result ────────────────────────────────────────
    if state["switched"]:
        result["is_overtaking"] = True
        if state["returned"]:
            result["overtake_type"] = "complete"
        else:
            result["overtake_type"] = "incomplete"

    # ── Periodic cleanup ────────────────────────────────────
    if frame_count - _last_cleanup_frame > _CLEANUP_INTERVAL:
        _cleanup_state()

    return result


def increment_frame():
    global frame_count
    frame_count += 1


def reset():
    global _LANE_SAMPLES, _LANE_CALIBRATION_DONE
    global _LANE_CENTER_1, _LANE_CENTER_2, _LANE_THRESHOLD
    global _state, frame_count, _last_cleanup_frame
    global _PEDESTRIAN_MAX_X, _PEDESTRIAN_BOUNDARY
    _LANE_SAMPLES.clear()
    _LANE_CALIBRATION_DONE = False
    _LANE_CENTER_1 = None
    _LANE_CENTER_2 = None
    _LANE_THRESHOLD = None
    _state.clear()
    frame_count = 0
    _last_cleanup_frame = 0
    _PEDESTRIAN_MAX_X = 0
    _PEDESTRIAN_BOUNDARY = None
