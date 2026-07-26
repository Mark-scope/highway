import os
import shutil
import random

random.seed(42)

OUT = "data/merged"
ROBO = "data/datasets"
AFRI = "data/Region-Specific African Road Obstacle Dataset for Autonomous Driving and ADAS/dataset"

TARGET_NAMES = ["car", "motorcycle", "tricycle", "bus", "truck"]

# Roboflow: bicycle=0, bus=1, car=2, keke=3, motorcycle=4, truck=5
# African:  2wheel=0, Car=1, Person=2, Tricycle=3, bus=4, domestic=5, minibus=6, potholes=7, speedbump=8, truck=9, wild=10

ROBO_MAP = {1: 3, 2: 0, 3: 2, 4: 1, 5: 4}
AFRI_MAP = {0: 1, 1: 0, 3: 2, 4: 3, 6: 3, 9: 4}


def process_split(src_images_dir, src_labels_dir, class_map, prefix, out_split, filter_labels=None):
    out_imgs = os.path.join(OUT, "images", out_split)
    out_labels = os.path.join(OUT, "labels", out_split)

    image_map = {}
    for fname in os.listdir(src_images_dir):
        name, ext = os.path.splitext(fname)
        if ext.lower() in (".jpg", ".jpeg", ".png", ".webp"):
            image_map[name] = os.path.join(src_images_dir, fname)

    if filter_labels is None:
        filter_labels = [f for f in os.listdir(src_labels_dir) if f.endswith(".txt")]

    stats = {"total": 0, "kept": 0, "empty": 0}
    img_count = 0

    for lname in filter_labels:
        if not lname.endswith(".txt"):
            continue
        name = lname[:-4]
        src_lpath = os.path.join(src_labels_dir, lname)
        if not os.path.isfile(src_lpath):
            continue

        with open(src_lpath) as f:
            lines = f.readlines()

        kept = []
        for line in lines:
            parts = line.split()
            if not parts:
                continue
            old_cls = int(parts[0])
            stats["total"] += 1
            if old_cls in class_map:
                kept.append(f"{class_map[old_cls]} " + " ".join(parts[1:]))
                stats["kept"] += 1

        if not kept:
            stats["empty"] += 1
            continue

        if name not in image_map:
            continue

        src_img = image_map[name]
        ext = os.path.splitext(src_img)[1].lower()
        dst_img = os.path.join(out_imgs, f"{prefix}_{name}.jpg")

        if ext == ".jpg":
            shutil.copy(src_img, dst_img)
        else:
            from PIL import Image
            try:
                Image.open(src_img).convert("RGB").save(dst_img, "JPEG", quality=90)
            except Exception as e:
                print(f"  Warning: failed to convert {src_img}: {e}")
                continue

        with open(os.path.join(out_labels, f"{prefix}_{name}.txt"), "w") as f:
            f.write("\n".join(kept) + "\n")

        img_count += 1

    return img_count, stats


def main():
    print("=" * 60)
    print("Merging datasets for 5-class vehicle detection")
    print("Target classes:", TARGET_NAMES)
    print("=" * 60)

    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    for sub in ["images/train", "images/val", "labels/train", "labels/val"]:
        os.makedirs(os.path.join(OUT, sub))

    # --- Roboflow dataset (preserve existing train/valid split) ---
    print("\n[1/3] Processing Roboflow dataset...")
    for src_split, out_split in [("train", "train"), ("valid", "val")]:
        src_imgs = os.path.join(ROBO, src_split, "images")
        src_lbls = os.path.join(ROBO, src_split, "labels")
        count, stats = process_split(src_imgs, src_lbls, ROBO_MAP, "rf", out_split)
        print(f"  {src_split} -> {out_split}: {count} imgs, {stats['kept']}/{stats['total']} annotations kept, {stats['empty']} empty labels")

    # --- African dataset (90/10 random split) ---
    print("\n[2/3] Processing African dataset...")
    afri_imgs = os.path.join(AFRI, "images")
    afri_lbls = os.path.join(AFRI, "labels")

    all_labels = sorted([f for f in os.listdir(afri_lbls) if f.endswith(".txt")])
    random.shuffle(all_labels)
    split_idx = int(len(all_labels) * 0.9)

    train_set = all_labels[:split_idx]
    val_set = all_labels[split_idx:]

    count, stats = process_split(afri_imgs, afri_lbls, AFRI_MAP, "af", "train", train_set)
    print(f"  train: {count} imgs, {stats['kept']}/{stats['total']} annotations kept, {stats['empty']} empty")
    count, stats = process_split(afri_imgs, afri_lbls, AFRI_MAP, "af", "val", val_set)
    print(f"  val:   {count} imgs, {stats['kept']}/{stats['total']} annotations kept, {stats['empty']} empty")

    # --- Write data.yaml ---
    print("\n[3/3] Writing data.yaml...")
    with open(os.path.join(OUT, "data.yaml"), "w") as f:
        f.write("train: ./images/train\n")
        f.write("val: ./images/val\n\n")
        f.write(f"nc: {len(TARGET_NAMES)}\n")
        f.write(f"names: {TARGET_NAMES}\n")

    # --- Summary ---
    train_n = len([f for f in os.listdir(os.path.join(OUT, "images", "train")) if f.endswith(".jpg")])
    val_n = len([f for f in os.listdir(os.path.join(OUT, "images", "val")) if f.endswith(".jpg")])

    print("\n" + "=" * 60)
    print("Merge Complete!")
    print("=" * 60)
    print(f"  Train: {train_n} images")
    print(f"  Val:   {val_n} images")
    print(f"  Total: {train_n + val_n} images")
    print(f"  Classes: {TARGET_NAMES}")
    print(f"  Output: {os.path.abspath(OUT)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
