# Risk Scoring Framework

The risk scoring framework in `risk.py` evaluates every detected vehicle and assigns a risk score (0–100) and a category based on its behaviour. It is called from `main.py` for every tracked vehicle on every frame.

---

## Three Detection Modes

Only two behaviours are monitored: **overspeeding** and **wrongful overtaking**. These produce three possible modes:

| Mode | Condition | Max Score |
|------|-----------|-----------|
| None | Neither behaviour | 0 (Safe) |
| 1 | Overspeeding only | 95 |
| 2 | Wrongful overtaking only | 95 |
| 3 | Both behaviours together | 100 |

If neither behaviour is detected the score is 0 and the vehicle is classified as **Safe** — no alert is published.

---

## Mode 1 — Overspeeding Only

**Score = speed_score + persistence_penalty** (capped at 95)

The speed score is calculated by `calculate_speed_score()` in `speed.py`. It measures how far the vehicle's current speed exceeds its class speed limit. The more excess speed, the higher the score (up to a maximum of 85 points in Mode 1).

The persistence penalty adds 0, 5, or 10 points depending on how many times this vehicle has been flagged before (first offence = 0, second = 5, third+ = 10).

**Example:** A car doing 85 km/h in a 50 km/h zone could receive a speed score of ~60. If it's a repeat offender (+10), the final score would be 70 → **Danger**.

---

## Mode 2 — Wrongful Overtaking Only

**Score = overtaking_reason_score + persistence_penalty** (capped at 95)

The overtaking score is determined by the **wrongfulness reason** string passed from `overtaking.py`. Each reason has a fixed severity:

| Reason | Score |
|--------|-------|
| Unsafe speed differential | 45 |
| Overtaking while speeding | 55 |
| Multiple vehicles overtaking simultaneously | 65 |
| Incomplete manoeuvre — failed to return to lane | 72 |
| Overtaking in prohibited zone | 85 |

Only the highest-matching reason is used; scores do not stack across reasons.

**Example:** A vehicle that overtakes in a prohibited zone (85) with no previous flags (0) would score 85 → **Critical**.

---

## Mode 3 — Both Behaviours

When both speeding and wrongful overtaking are detected simultaneously, a combined framework distributes weight across four factors:

| Factor | Max Points | Description |
|--------|-----------|-------------|
| Speed score | 40 | Excess speed (capped lower than Mode 1) |
| Overtaking reason | 25 | Reason severity, capped at 25 |
| Combined bonus | 20 | Fixed bonus for doing both |
| Persistence | 15 | Repeat offender penalty, scaled up |
| **Total** | **100** | |

The combined bonus reflects that simultaneous offences are inherently more dangerous than either alone. Persistence is also weighted higher (0/8/15 instead of 0/5/10) because a repeat offender doing both behaviours poses the greatest risk.

**Example:** A repeat offender (+15) overtaking multiple vehicles at once (65→25 capped) while speeding (+30 speed score) with the combined bonus (+20) would score 90 → **Critical**.

---

## Category Bands

The final risk score maps to one of six categories:

| Score Range | Category | Published to Dashboard |
|-------------|----------|----------------------|
| 0 | Safe | No |
| 1–20 | Monitoring | No |
| 21–40 | Advisory | No |
| 41–60 | Warning | Yes |
| 61–80 | Danger | Yes |
| 81–100 | Critical | Yes |

Only **Warning** and above trigger MQTT alerts to the Firebase Realtime Database. Monitoring and Advisory scores are tracked internally but not forwarded.

---

## Persistence Tracking

The framework remembers how many times each vehicle has been flagged in the current session using an in-memory dictionary (`persistence_counts`). This prevents repeat offenders from being scored the same as first-time violators.

- 0 previous flags → 0 points
- 1 previous flag → +5 (or +8 in Mode 3)
- 2+ previous flags → +10 (or +15 in Mode 3)

The count is incremented only when an alert is published (Warning and above), not for every unsafe frame. This avoids inflating the persistence score through repeated triggers of the same incident.

---

## Data Flow

```
main.py (analysis_thread)
  │
  ├─ speed.py → calculate_speed_score()
  │    Returns a score 0–max (85 for Mode 1, 40 for Mode 3)
  │
  ├─ overtaking.py
  │    Returns is_wrongful (bool) + reason (string)
  │
  ├─ risk.py → calculate_risk()
  │    Combines speed + overtaking + persistence
  │    Returns risk_score, risk_category, mode
  │
  └─ MQTT publish (if category ∈ {Warning, Danger, Critical})
       Returns track_id, vehicle_type, speed, risk_score,
       risk_category, mode, overtake_reason, timestamp
```

---

## Final Notes

- The speed score formula and class speed limits are defined in `speed.py`
- The overtaking wrongfulness detection and reasons are defined in `overtaking.py`
- `record_flag()` is called by `main.py` after publishing to increment the persistence counter
- Risk scores are recalculated every frame per vehicle, not accumulated over time
