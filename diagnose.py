import os
import cv2
import csv
from ultralytics import YOLO

# Change to the absolute project directory
os.chdir(r"C:\Users\ivan asimenu\Desktop\mark\project\highway")

VIDEO_PATH = "../vids/capture_1.MOV"
MODEL_PATH = "yolov8n.pt"
OUTPUT_CSV = "detection_log.csv"

VEHICLES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

# Open CSV for writing
with open(OUTPUT_CSV, "w", newline="") as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(["frame", "track_id", "class", "confidence", "width", "height", "aspect_ratio", "area"])

    model = YOLO(MODEL_PATH)
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"ERROR: Could not open video: {VIDEO_PATH}")
        exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video loaded — {total_frames} frames at {fps:.1f} FPS")
    print(f"Logging detections to {OUTPUT_CSV}")

    # Reset video position for better starting frame
    cap.set(cv2.CAP_PROP_POS_MSEC, 500)  # Start a bit further in

    frame_count = 0
    detected_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1

        if frame_count % 300 == 0:
            print(f"Processing frame {frame_count}...")

        results = model(frame, conf=0.25, verbose=False)

        for result in results:
            if result.boxes.id is not None:
                for i, box in enumerate(result.boxes):
                    class_id = int(box.cls)
                    confidence = float(box.conf)
                    if class_id not in VEHICLES:
                        continue

                    class_name = VEHICLES[class_id]
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]
                    width = x2 - x1
                    height = y2 - y1
                    aspect_ratio = width / height if height > 0 else 0
                    area = width * height

                    track_id = int(box.id) if box.id is not None else -1

                    writer.writerow([
                        frame_count,
                        track_id,
                        class_name,
                        round(confidence, 3),
                        width,
                        height,
                        round(aspect_ratio, 3),
                        area
                    ])
                    detected_count += 1

    cap.release()

print(f"\nDone! Processed {frame_count} frames with {detected_count} vehicle detections to {OUTPUT_CSV}")