"""
Speed Calibration Tool

Measures the real-world distance represented by the detection zone
(LINE_A to LINE_B) by letting you click two points on a video frame
and entering a known real-world distance.

Reference measurements (Ghanaian roads):
  - Lane width:        3.3–3.5 m
  - Dash marking:      3.0–6.0 m (segment)
  - Dash gap:          6.0–9.0 m
  - Car width:         ~1.8 m
  - Car length:        ~4.5 m
  - SUV length:        ~4.8 m
  - Motorcycle length: ~2.0 m
  - Bus length:        ~12.0 m
  - Truck length:      ~16.0 m

Usage:
  python calibrate.py ../vids/capture_1.MOV
"""

import sys, os
import cv2
import numpy as np

HEADLESS = os.environ.get("HEADLESS", "0") == "1"
if HEADLESS:
    print("ERROR: calibrate.py requires a display (mouse clicks).")
    print("  Set HEADLESS=0 or run on a machine with a display.")
    sys.exit(1)

sys.path.insert(0, os.path.dirname(__file__))
from speed import LINE_A, LINE_B, PIXELS_BETWEEN_LINES

points = []
current_frame = None


def mouse_callback(event, x, y, flags, param):
    global points
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
        img = current_frame.copy()
        for i, p in enumerate(points):
            cv2.circle(img, p, 6, (0, 255, 255), -1)
            cv2.putText(img, str(i + 1), (p[0] + 8, p[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        if len(points) == 2:
            cv2.line(img, points[0], points[1], (0, 255, 255), 2)
            mid = ((points[0][0] + points[1][0]) // 2,
                   (points[0][1] + points[1][1]) // 2)
            cv2.putText(img, "DISTANCE", mid, cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 255), 2)
        cv2.imshow("Calibrate", img)


def main():
    global current_frame, points

    if len(sys.argv) < 2:
        print("Usage: python calibrate.py <video_path>")
        print(f"  e.g. python calibrate.py ../vids/capture_1.MOV")
        sys.exit(1)

    video_path = sys.argv[1]
    if not os.path.exists(video_path):
        print(f"Video not found: {video_path}")
        sys.exit(1)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Cannot open video: {video_path}")
        sys.exit(1)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"\nVideo: {video_path}  ({total_frames} frames)")

    # Find a good frame — seek to ~30% in where the road is visible
    cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames // 3)
    ret, frame = cap.read()
    if not ret:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ret, frame = cap.read()
    cap.release()

    if not ret:
        print("Failed to read video")
        sys.exit(1)

    current_frame = frame.copy()
    img = frame.copy()

    # Draw current detection lines
    h, w = img.shape[:2]
    cv2.line(img, (0, LINE_A), (w, LINE_A), (0, 255, 0), 2)
    cv2.putText(img, "LINE_A", (10, LINE_A - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.line(img, (0, LINE_B), (w, LINE_B), (0, 255, 0), 2)
    cv2.putText(img, "LINE_B", (10, LINE_B - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Mark detection zone
    overlay = img.copy()
    cv2.rectangle(overlay, (0, LINE_A), (w, LINE_B), (0, 255, 0), -1)
    cv2.addWeighted(overlay, 0.08, img, 0.92, 0, img)

    print("\n" + "=" * 60)
    print("SPEED CALIBRATION")
    print("=" * 60)
    print(f"\nCurrent detection zone: LINE_A={LINE_A} px → LINE_B={LINE_B} px")
    print(f"Current pixel span:    {PIXELS_BETWEEN_LINES} px")
    print(f"Current REAL_WORLD_METRES: 10.0 (PLACEHOLDER)")
    print(f"Current scale:         10.0 / {PIXELS_BETWEEN_LINES} = {10.0/PIXELS_BETWEEN_LINES:.4f} m/px")
    print("\n" + "-" * 60)
    print("INSTRUCTIONS:")
    print("1. Find a known-distance object in the detection zone")
    print("   (lane width, dashed line marking, or vehicle length)")
    print("2. Click TWO points to measure it")
    print("3. Enter the real-world distance in metres")
    print("4. The script calculates the correct REAL_WORLD_METRES")
    print("-" * 60)
    print("\nReference distances for Ghanaian roads:")
    print("  Lane width:          3.3 m")
    print("  Dash marking:        3.0 m (segment) / 6.0 m (segment)")
    print("  Dash segment + gap:  9.0 m")
    print("  Car length:          4.5 m")
    print("  SUV length:          4.8 m")
    print("  Bus length:          12.0 m")
    print("  Truck length:        16.0 m")
    print("\n[Window shows detection zone highlighted in green]")
    print("Press 'n' to skip to next frame, 'q' to quit\n")

    cv2.namedWindow("Calibrate")
    cv2.setMouseCallback("Calibrate", mouse_callback)
    cv2.imshow("Calibrate", img)
    print("Waiting for clicks...")

    while True:
        key = cv2.waitKey(1) & 0xFF

        if key == ord('n'):
            # Try next frame
            print("Loading next frame...")
            cap = cv2.VideoCapture(video_path)
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(total_frames - 1,
                   cap.get(cv2.CAP_PROP_POS_FRAMES) + 30))
            ret, current_frame = cap.read()
            cap.release()
            if ret:
                points = []
                # Redraw detection lines on new frame
                img = current_frame.copy()
                cv2.line(img, (0, LINE_A), (w, LINE_A), (0, 255, 0), 2)
                cv2.putText(img, "LINE_A", (10, LINE_A - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.line(img, (0, LINE_B), (w, LINE_B), (0, 255, 0), 2)
                cv2.putText(img, "LINE_B", (10, LINE_B - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                overlay = img.copy()
                cv2.rectangle(overlay, (0, LINE_A), (w, LINE_B), (0, 255, 0), -1)
                cv2.addWeighted(overlay, 0.08, img, 0.92, 0, img)
                cv2.imshow("Calibrate", img)
            continue

        elif key == ord('q'):
            print("Quit.")
            break

        # If two points have been clicked
        if len(points) == 2:
            x1, y1 = points[0]
            x2, y2 = points[1]
            pixel_dist = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5

            print(f"\nMeasured: {pixel_dist:.0f} pixels between clicked points")
            real_dist = input("Enter real-world distance in metres (e.g. 3.3): ").strip()

            try:
                real_dist = float(real_dist)
            except ValueError:
                print("Invalid number. Restarting...")
                points = []
                continue

            if real_dist <= 0:
                print("Distance must be positive. Restarting...")
                points = []
                continue

            # Calculate scale: metres per pixel at this depth
            m_per_px = real_dist / pixel_dist
            # Scale up to the full pixel span
            calibrated_metres = m_per_px * PIXELS_BETWEEN_LINES

            print("\n" + "=" * 60)
            print("CALIBRATION RESULT")
            print("=" * 60)
            print(f"  Pixel distance measured: {pixel_dist:.0f} px")
            print(f"  Real-world distance:     {real_dist:.1f} m")
            print(f"  Scale at this depth:     {m_per_px:.4f} m/px")
            print(f"  Detection zone span:     {PIXELS_BETWEEN_LINES} px")
            print(f"  REAL_WORLD_METRES:       {calibrated_metres:.1f} m")
            print(f"  New scale:               {calibrated_metres / PIXELS_BETWEEN_LINES:.4f} m/px")
            print()

            # Visual feedback
            img = current_frame.copy()
            cv2.line(img, (0, LINE_A), (w, LINE_A), (0, 255, 0), 2)
            cv2.line(img, (0, LINE_B), (w, LINE_B), (0, 255, 0), 2)
            cv2.line(img, points[0], points[1], (255, 0, 255), 3)
            cv2.putText(img, f"{real_dist:.1f}m", points[0],
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
            cv2.putText(img, f"REAL_WORLD_METRES = {calibrated_metres:.1f}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
            cv2.imshow("Calibrate", img)

            apply = input(f"\nApply REAL_WORLD_METRES = {calibrated_metres:.1f} to speed.py? [y/N]: ").strip().lower()
            if apply == "y":
                speed_py = os.path.join(os.path.dirname(__file__), "speed.py")
                with open(speed_py, "r", encoding="utf-8") as f:
                    content = f.read()
                old = f"REAL_WORLD_METRES    = 10.0"
                new = f"REAL_WORLD_METRES    = {calibrated_metres:.1f}"
                if old in content:
                    content = content.replace(old, new)
                    with open(speed_py, "w", encoding="utf-8") as f:
                        f.write(content)
                    print(f"  ✓ Updated {speed_py}")
                    print(f"    REAL_WORLD_METRES: 10.0 → {calibrated_metres:.1f}")
                else:
                    print(f"  ✗ Could not find '{old}' in speed.py — update manually.")
            else:
                print("  Skipped. Update speed.py manually:")
                print(f"    REAL_WORLD_METRES = {calibrated_metres:.1f}")
            print("\nPress any key to continue or 'q' to quit.")
            cv2.waitKey(0)
            points = []

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
