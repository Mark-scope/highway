# ══════════════════════════════════════════════════════════════
#  risk.py
#
#  Handles the complete risk scoring framework.
#  Called from main.py analysis_thread for every detected vehicle.
#
#  Three modes:
#    Mode 1 — Overspeeding only        (max 95 pts)
#    Mode 2 — Wrongful overtaking only (max 95 pts)
#    Mode 3 — Both detected            (max 100 pts)
#
#  Returns:
#    risk_score    — 0 to 100 (float)
#    risk_category — "Monitoring" / "Advisory" / "Warning" /
#                    "Danger" / "Critical"
#    mode          — 1, 2, or 3 (int)
# ══════════════════════════════════════════════════════════════

from speed import calculate_speed_score


# ── Wrongful overtaking reason scores (Mode 2 and Mode 3) ─────
# Each reason has a fixed score reflecting its danger level.
# Only the highest-scoring reason is used — they do not add up.
# These map directly from the wrongfulness reasons in overtaking.py
OVERTAKING_REASON_SCORES = {
    "Unsafe speed differential":               45,
    "Overtaking while speeding":               55,
    "Multiple vehicles overtaking simultaneously": 65,
    "Incomplete manoeuvre — failed to return to lane": 72,
    "Overtaking in prohibited zone":           85,
}

# Fallback score if the reason string does not match any key
# (should not happen but good to handle it safely)
DEFAULT_OVERTAKING_SCORE = 45


# ── Persistence tracking ───────────────────────────────────────
# Counts how many times each vehicle has been flagged
# with a publishable alert (Warning and above) in this session.
# Stored in memory — fast to read and write every frame.
# Key   = track_id
# Value = number of times flagged
persistence_counts = {}


# ══════════════════════════════════════════════════════════════
#  FUNCTION 1 — get_persistence_score
#
#  Returns the persistence penalty points for a vehicle
#  based on how many times it has been flagged before.
#
#  0 previous flags  →  0 pts  (first offence)
#  1 previous flag   →  5 pts
#  2+ previous flags → 10 pts  (repeat offender)
# ══════════════════════════════════════════════════════════════
def get_persistence_score(track_id):
    count = persistence_counts.get(track_id, 0)
    if count == 0:
        return 0
    elif count == 1:
        return 5
    else:
        return 10


# ══════════════════════════════════════════════════════════════
#  FUNCTION 2 — record_flag
#
#  Call this every time a vehicle generates a Warning or above.
#  It increments the flag count so the next calculation
#  picks up the persistence penalty.
#
#  main.py calls this after deciding to publish an alert.
# ══════════════════════════════════════════════════════════════
def record_flag(track_id):
    persistence_counts[track_id] = persistence_counts.get(track_id, 0) + 1


# ══════════════════════════════════════════════════════════════
#  FUNCTION 3 — get_overtaking_score
#
#  Looks up the score for a wrongfulness reason string.
#  Returns the highest matching score.
#  If the reason is empty or unrecognised, returns 0.
# ══════════════════════════════════════════════════════════════
def get_overtaking_score(reason):
    if not reason:
        return 0
    # Check if the reason string contains any of our known reasons
    # (using 'in' so partial matches work if the string is slightly different)
    for known_reason, score in OVERTAKING_REASON_SCORES.items():
        if known_reason.lower() in reason.lower():
            return score
    return DEFAULT_OVERTAKING_SCORE


# ══════════════════════════════════════════════════════════════
#  FUNCTION 4 — get_category
#
#  Takes a risk score (0–100) and returns the category name.
#
#  This is the five-band system you described:
#    1  – 20  →  Monitoring
#    21 – 40  →  Advisory
#    41 – 60  →  Warning
#    61 – 80  →  Danger
#    81 – 100 →  Critical
#
#  Score of 0 means no violation — returns "Safe"
#  (Safe events are never published to the dashboard)
# ══════════════════════════════════════════════════════════════
def get_category(score):
    if score <= 0:
        return "Safe"
    elif score <= 20:
        return "Monitoring"
    elif score <= 40:
        return "Advisory"
    elif score <= 60:
        return "Warning"
    elif score <= 80:
        return "Danger"
    else:
        return "Critical"


# ══════════════════════════════════════════════════════════════
#  FUNCTION 5 — calculate_risk  ← THE MAIN FUNCTION
#
#  This is the function main.py calls every frame per vehicle.
#
#  Parameters:
#    track_id           — ByteTrack persistent vehicle ID
#    vehicle_type       — "car", "truck", "bus", "motorcycle"
#    speed_kph          — current estimated speed (float)
#    is_speeding        — True if speed exceeds class limit (bool)
#    is_wrongful        — True if wrongful overtaking confirmed (bool)
#    overtake_reason    — the reason string from overtaking.py (str)
#
#  Returns:
#    risk_score         — final score 0–100 (float)
#    risk_category      — category name string
#    mode               — which mode was applied (1, 2, or 3)
# ══════════════════════════════════════════════════════════════
def calculate_risk(track_id, vehicle_type, speed_kph,
                   is_speeding, is_wrongful, overtake_reason):

    # ── Step 1: Determine which mode applies ──────────────────
    #
    # You explained this perfectly:
    # Mode 3 → both speeding AND wrongful overtaking
    # Mode 1 → only speeding
    # Mode 2 → only wrongful overtaking
    # None   → neither (safe vehicle, score = 0)

    if is_speeding and is_wrongful:
        mode = 3
    elif is_speeding and not is_wrongful:
        mode = 1
    elif is_wrongful and not is_speeding:
        mode = 2
    else:
        # Neither behaviour — vehicle is safe
        return 0.0, "Safe", 0


    # ── Step 2: Calculate score based on mode ─────────────────

    # ── MODE 1: Overspeeding only ──────────────────────────────
    # Formula: min(85, (excess / 30) × 85) + persistence
    # Maximum: 95 points
    if mode == 1:
        speed_score       = calculate_speed_score(speed_kph, vehicle_type,
                                                  max_score=85)
        persistence_score = get_persistence_score(track_id)
        risk_score        = speed_score + persistence_score


    # ── MODE 2: Wrongful overtaking only ──────────────────────
    # Score comes from the wrongfulness reason (fixed values)
    # Maximum: 95 points
    elif mode == 2:
        overtaking_score  = get_overtaking_score(overtake_reason)
        persistence_score = get_persistence_score(track_id)
        risk_score        = overtaking_score + persistence_score


    # ── MODE 3: Both behaviours detected ──────────────────────
    # Uses the combined framework:
    #   Factor 1 — Speed score          max 40
    #   Factor 2 — Overtaking reason    max 25
    #   Factor 3 — Combined bonus       max 20
    #   Factor 4 — Persistence          max 15
    # Maximum: 100 points
    elif mode == 3:

        # Factor 1 — Speed score (max 40 in Mode 3)
        speed_score = calculate_speed_score(speed_kph, vehicle_type,
                                            max_score=40)

        # Factor 2 — Wrongfulness reason score
        # But in Mode 3 the reason scores are capped at 25
        # because the combined framework redistributes weight
        overtaking_score = min(25, get_overtaking_score(overtake_reason))

        # Factor 3 — Combined behaviour bonus
        # Both behaviours confirmed = 20 pts
        combined_bonus = 20

        # Factor 4 — Persistence (max 15 in Mode 3)
        # In Mode 3 persistence is weighted higher because
        # doing both behaviours repeatedly is most dangerous
        raw_persistence   = get_persistence_score(track_id)
        # Scale 0/5/10 → 0/8/15 for Mode 3
        if raw_persistence == 0:
            persistence_score = 0
        elif raw_persistence == 5:
            persistence_score = 8
        else:
            persistence_score = 15

        risk_score = (speed_score + overtaking_score +
                      combined_bonus + persistence_score)


    # ── Step 3: Cap the score to its mode maximum ─────────────
    if mode in (1, 2):
        risk_score = min(95, risk_score)
    else:
        risk_score = min(100, risk_score)

    risk_score = round(risk_score, 1)


    # ── Step 4: Get the category for this score ───────────────
    risk_category = get_category(risk_score)


    # ── Step 5: Return everything to main.py ──────────────────
    return risk_score, risk_category, mode