import cv2, os
from ultralytics import YOLO

VIDEOS = [
    ("../vids/capture_1.MOV", "cam1"),
    ("../vids/capture_2.MOV", "cam2"),
    ("../vids/A Day of Travel With Me.mp4", "travel"),
]
OUTPUT_DIR = "ghana_plate_frames"
os.makedirs(OUTPUT_DIR, exist_ok=True)

model = YOLO('yolov8n.pt')
total_saved = 0

for video_path, prefix in VIDEOS:
    if not os.path.exists(video_path):
        print(f"Skipping {video_path} — not found")
        continue

    cap = cv2.VideoCapture(video_path)
    saved = 0

    for frame_num in range(9999):
        ret, frame = cap.read()
        if not ret:
            break
        if frame_num % 15 != 0:
            continue

        results = model(frame, conf=0.4, verbose=False)
        vehicles = [b for b in results[0].boxes if int(b.cls) in (2, 3, 5, 7)]

        if 1 <= len(vehicles) <= 6:
            path = os.path.join(OUTPUT_DIR, f'{prefix}_frame_{frame_num:04d}.jpg')
            cv2.imwrite(path, frame)
            saved += 1
            total_saved += 1

    cap.release()
    print(f'{video_path}: {saved} frames saved')

print(f'\nTotal: {total_saved} frames in {OUTPUT_DIR}/')
