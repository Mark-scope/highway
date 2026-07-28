import os
import sys
import random
import cv2
import numpy as np

HEADLESS = os.environ.get("HEADLESS", "0") == "1"
DATASET = "data/merged"
CLASSES = ["car", "motorcycle", "tricycle", "bus", "truck"]
COLORS = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]


def draw_boxes(img, labels_path):
    if not os.path.exists(labels_path):
        return img, 0
    h, w = img.shape[:2]
    count = 0
    with open(labels_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls = int(parts[0])
            cx, cy, bw, bh = map(float, parts[1:5])
            x1 = int((cx - bw / 2) * w)
            y1 = int((cy - bh / 2) * h)
            x2 = int((cx + bw / 2) * w)
            y2 = int((cy + bh / 2) * h)
            color = COLORS[cls % len(COLORS)]
            label = CLASSES[cls] if cls < len(CLASSES) else f"cls_{cls}"
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            count += 1
    return img, count


def main():
    for split in ["train", "val"]:
        img_dir = os.path.join(DATASET, "images", split)
        lbl_dir = os.path.join(DATASET, "labels", split)
        images = [f for f in os.listdir(img_dir) if f.endswith(".jpg")]
        if not images:
            print(f"No images in {split}")
            continue
        samples = random.sample(images, min(8, len(images)))
        for fname in samples:
            img = cv2.imread(os.path.join(img_dir, fname))
            if img is None:
                continue
            lbl_path = os.path.join(lbl_dir, os.path.splitext(fname)[0] + ".txt")
            img, n = draw_boxes(img, lbl_path)
            if HEADLESS:
                print(f"{split} | {fname} | {n} objects (HEADLESS)")
            else:
                cv2.imshow(f"{split} | {fname} | {n} objects", img)
        if HEADLESS:
            print(f"{split}: {len(samples)} images checked (HEADLESS mode)")
        else:
            print(f"{split}: showing {len(samples)} images. Press any key on each window to continue.")
            cv2.waitKey(0)
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
