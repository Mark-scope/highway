import cv2
import threading
import queue
import json
import time
import os
from ultralytics import YOLO
from collections import defaultdict
import paho.mqtt.client as mqtt
from speed import update_speed, LINE_A, LINE_B
from risk import calculate_risk, record_flag
from overtaking import ROAD_DIRECTION, update_overtaking, increment_frame
from anpr import detect_plate_from_crop

# ── Queues connecting the threads ─────────────────────────────
frame_queue   = queue.Queue(maxsize=10)   # Thread 1 → Thread 2
event_queue   = queue.Queue(maxsize=50)   # Thread 2 → Thread 4
display_queue = queue.Queue(maxsize=5)    # Thread 2 → Thread 3

# ── Constants ─────────────────────────────────────────────────
VEHICLES    = {2, 3, 5, 7}   # car, motorcycle, bus, truck
HEADLESS    = os.environ.get("HEADLESS", "0") == "1"

# ── Shared model and track history ────────────────────────────
model         = YOLO('yolov8n.pt')
track_history = defaultdict(list)
current_speeds = {}
plate_numbers = {}   # track_id → plate text string
frame_counter = 0    # global frame counter for ANPR cache

# ── Thread shutdown signal ────────────────────────────────────
shutdown_event = threading.Event()

# ── Alert deduplication ───────────────────────────────────────
last_alert_time = {}
ALERT_COOLDOWN = 3.0   # seconds between alerts per vehicle

# =============================================================
#  THREAD 1 — Capture
#  Reads frames from the video source as fast as possible.
#  Drops frames silently if the analysis thread is falling behind.
# =============================================================
def capture_thread(source):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Could not open video source: {source}")
        shutdown_event.set()
        return

    # ── Get the video's actual frame rate ─────────────────────
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0 or fps is None:
        fps = 30   # fallback if fps cannot be read
    frame_delay = 1.0 / fps   # seconds to wait between frames

    print(f"[Thread 1] Capture started — {fps:.1f} FPS")

    while cap.isOpened():
        start = time.time()

        ret, frame = cap.read()
        if not ret:
            print("[Thread 1] Video ended")
            break

        try:
            frame_queue.put_nowait(frame)
        except queue.Full:
            pass

        # ── Sleep for the remainder of the frame interval ─────
        elapsed = time.time() - start
        sleep_time = frame_delay - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)

    cap.release()
    print("[Thread 1] Capture stopped")
    shutdown_event.set()


# =============================================================
#  THREAD 2 — Analysis
#  Picks up frames, runs detection + tracking, calculates speed,
#  checks for overtaking, classifies risk, then:
#   - pushes annotated frame to display_queue
#   - pushes risk events to event_queue
# =============================================================
def analysis_thread():
    global frame_counter
    print("[Thread 2] Analysis started")
    while not shutdown_event.is_set():
        try:
            frame = frame_queue.get(timeout=0.5)
        except queue.Empty:
            continue

        try:
            # ── Detection and tracking ────────────────────────
            results = model.track(
                frame,
                conf=0.4,
                tracker="bytetrack.yaml",
                persist=True,
                verbose=False
            )

            # ── Push annotated frame to display ───────────────
            annotated = results[0].plot()

            h, w = annotated.shape[:2]
            cv2.line(annotated, (0, LINE_A), (w, LINE_A), (0, 255, 255), 2)
            cv2.line(annotated, (0, LINE_B), (w, LINE_B), (255, 0, 0),  2)
            try:
                display_queue.put_nowait(annotated)
            except queue.Full:
                pass

            # ── Skip frame if no tracked vehicles ─────────────
            if results[0].boxes.id is None:
                continue

            increment_frame()
            frame_counter += 1

            # ── Process each detected vehicle ─────────────────
            for box in results[0].boxes:
                cls_id = int(box.cls)
                if cls_id not in VEHICLES:
                    continue

                track_id     = int(box.id)
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]
                cx, cy       = int((x1 + x2) // 2), int((y1 + y2) // 2)
                vtype        = model.names[cls_id]

                # ── ANPR: detect plate for this vehicle ────────
                vehicle_crop = frame[y1:y2, x1:x2]
                plate_result = detect_plate_from_crop(
                    vehicle_crop, track_id, frame_counter,
                    vehicle_bbox=(x1, y1, x2, y2)
                )
                plate_text = plate_result["plate_text"]
                if plate_text:
                    plate_numbers[track_id] = plate_text

                # Draw plate bounding box on annotated frame
                plate_bbox = plate_result.get("plate_bbox_in_frame")
                if plate_bbox:
                    px1, py1, px2, py2 = plate_bbox
                    cv2.rectangle(annotated, (px1, py1), (px2, py2), (0, 255, 0), 2)
                    label = plate_numbers.get(track_id, "")
                    if label:
                        cv2.putText(annotated, label, (px1, py1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                # ── Store centroid trail ───────────────────────
                track_history[track_id].append((cx, cy))
                if len(track_history[track_id]) > 30:
                    track_history[track_id].pop(0)

                # ── Speed estimation ───────────────────────────
                speed_kph, is_speeding, speed_score = update_speed(
                    track_id, cx, cy, vtype, current_speeds
                )

                # ── Overtaking detection ───────────────────────
                overtaking_result = update_overtaking(track_id, cx, track_history)
                is_overtaking = overtaking_result["is_overtaking"]
                overtake_type = overtaking_result["overtake_type"]
                pedestrian_violation = overtaking_result["pedestrian_violation"]

                # ── Wrongful overtaking classification ─────────
                is_wrongful = False
                overtake_reason = ""
                if pedestrian_violation:
                    is_wrongful = True
                    overtake_reason = "Vehicle entered pedestrian walkway"
                elif is_overtaking:
                    if ROAD_DIRECTION == "two_way":
                        is_wrongful = True
                        overtake_reason = "Overtaking in prohibited zone"
                    elif is_speeding:
                        is_wrongful = True
                        overtake_reason = "Overtaking while speeding"

                # ── Risk classification ────────────────────────
                risk_score, risk_category, mode = calculate_risk(
                    track_id, vtype, speed_kph,
                    is_speeding, is_wrongful, overtake_reason
                )

                # ── Print every detection to terminal ─────────
                plate_display = plate_numbers.get(track_id, "N/A")
                print(
                    f"[Detection] {vtype:<12} #{track_id:<4} | "
                    f"plate: {plate_display:<8} | "
                    f"speed: {speed_kph:>6.1f} km/h | "
                    f"score: {risk_score:>5.1f} | "
                    f"category: {risk_category}"
                )

                if risk_category not in ("Safe", "Monitoring"):
                    event = {
                        "track_id":        track_id,
                        "plate_number":    plate_numbers.get(track_id, ""),
                        "vehicle_type":    vtype,
                        "speed_kph":       round(speed_kph, 2),
                        "is_speeding":     is_speeding,
                        "overtaking":      is_wrongful,
                        "overtake_type":   overtake_type,
                        "pedestrian_violation": pedestrian_violation,
                        "overtake_reason": overtake_reason,
                        "risk_score":      risk_score,
                        "risk_category":   risk_category,
                        "mode":            mode,
                        "position":        {"x": cx, "y": cy}
                    }
                    try:
                        event_queue.put_nowait(event)
                        record_flag(track_id)
                    except queue.Full:
                        pass
        except Exception as e:
            print(f"[Thread 2] Error processing frame: {e}")
            continue

    print("[Thread 2] Analysis stopped")


# =============================================================
#  THREAD 3 — Display
#  Shows the annotated video frame in a window.
#  Receives already-processed frames from Thread 2 —
#  never runs the model itself.
# =============================================================

def display_thread():
    if HEADLESS:
        print("[Thread 3] Display disabled (HEADLESS mode)")
        return
    print("[Thread 3] Display started — press Q to quit")
    while not shutdown_event.is_set():
        try:
            frame = display_queue.get(timeout=0.5)
            cv2.imshow('Highway Detection', frame)
            if cv2.waitKey(1) == ord('q'):
                print("[Thread 3] Quit signal received")
                shutdown_event.set()
                break
        except queue.Empty:
            continue
    cv2.destroyAllWindows()

# =============================================================
#  THREAD 4 — Alert Publisher
#  Waits for risk events and publishes them via MQTT.
#  Network calls are isolated here so they never slow
#  down the detection or display threads.
def alert_thread():
    print("[Thread 4] Alert publisher started")
    try:
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        client.connect("localhost", 1883)
        mqtt_connected = True
        print("[Thread 4] MQTT broker connected")
    except Exception as e:
        print(f"[Thread 4] MQTT connection failed: {e}")
        print("[Thread 4] Alerts will print to terminal only")
        mqtt_connected = False

    while not shutdown_event.is_set():
        try:
            event = event_queue.get(timeout=0.5)
        except queue.Empty:
            continue

        # ── Alert deduplication per vehicle ────────────────────
        tid = event["track_id"]
        now = time.time()
        if tid in last_alert_time and now - last_alert_time[tid] < ALERT_COOLDOWN:
            continue
        last_alert_time[tid] = now

        alert_msg = (
            f"ALERT → {event['risk_category'].upper()}: "
            f"{event['vehicle_type']} #{event['track_id']} "
            f"[{event.get('plate_number', 'N/A')}] "
            f"@ {event['speed_kph']:.1f} km/h"
        )
        print(f"\n{'='*50}")
        print(alert_msg)
        print(f"{'='*50}\n")

        if mqtt_connected:
            try:
                client.publish("highway/alerts", json.dumps(event))
            except Exception as e:
                print(f"[Thread 4] MQTT publish failed: {e}")


# =============================================================
#  ENTRY POINT — Start all four threads
# =============================================================
if __name__ == "__main__":

    VIDEO_SOURCE = '../vids/capture_2.MOV'
    # VIDEO_SOURCE = 0   # ← swap to this when Pi camera is connected

    print("="*50)
    print(" Highway Detection System — Starting up")
    print(f" Source : {VIDEO_SOURCE}")
    print(f" Limits per class: car=90, motorcycle=90, bus=80, truck=70 km/h")
    print("="*50)

    display_label = " (HEADLESS: skipped)" if HEADLESS else ""
    t1 = threading.Thread(target=capture_thread,  args=(VIDEO_SOURCE,), daemon=True)
    t2 = threading.Thread(target=analysis_thread,                        daemon=True)
    t3 = threading.Thread(target=display_thread,                         daemon=True)
    t4 = threading.Thread(target=alert_thread,                           daemon=True)

    t1.start()
    t2.start()
    t3.start()
    t4.start()

    # Wait for all threads to finish
    t1.join()
    print("[Main] Capture thread ended")
    for i, t in enumerate([t2, t3, t4], start=2):
        t.join(timeout=2.0)
        print(f"[Main] Thread {i} joined")
    if not HEADLESS:
        cv2.destroyAllWindows()
    print("[Main] Shutdown complete")