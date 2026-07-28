import os, sys, subprocess, glob, warnings

warnings.filterwarnings("ignore")

DATASET_DIR = "/workspace/vehicle_dataset_data"
DATASET_PATH = os.path.join(DATASET_DIR, "data.yaml")

if not os.path.exists(DATASET_PATH):
    print(f"Dataset not found at {DATASET_DIR}")
    print("Upload via SCP:")
    print("  scp -P <PORT> -r data/merged root@<IP>:/workspace/vehicle_dataset_data")
    sys.exit(1)

print("=" * 60)
print("YOLOv8 Vehicle Detection Training")
print("=" * 60)
print(f"Dataset: {DATASET_DIR}")

with open(DATASET_PATH) as f:
    print(f.read())

train_count = len(os.listdir(os.path.join(DATASET_DIR, "images", "train")))
val_count = len(os.listdir(os.path.join(DATASET_DIR, "images", "val")))
print(f"Train: {train_count} images  Val: {val_count} images  Total: {train_count + val_count}")

print("\nInstalling ultralytics...")
subprocess.run([sys.executable, "-m", "pip", "install", "ultralytics", "-q"], check=True)

from ultralytics import YOLO
import torch

print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

print("\nStarting training (100 epochs)...")
model = YOLO("yolov8n.pt")

results = model.train(
    data=DATASET_PATH,
    epochs=100,
    imgsz=640,
    batch=16,
    project="/workspace/runs",
    name="vehicle_detection",
    patience=10,
    save=True,
    save_period=10,
    device=0,
    workers=4,
    augment=True,
    mosaic=1.0,
    mixup=0.1,
    copy_paste=0.1,
    flipud=0.0,
    fliplr=0.5,
    cache=True,
)

print("\n" + "=" * 60)
print("Training complete!")
print("=" * 60)

# Show results
import pandas as pd
results_dirs = sorted(glob.glob("/workspace/runs/vehicle_detection*"))
if results_dirs:
    results_dir = results_dirs[-1]
    csv_path = os.path.join(results_dir, "results.csv")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        print("\nTraining Results (last 10 epochs):")
        print(df.tail(10).to_string())
        print(f"\nBest mAP50:    {df['metrics/mAP50(B)'].max():.4f}")
        print(f"Best mAP50-95: {df['metrics/mAP50-95(B)'].max():.4f}")

    # Validate
    best_model_path = os.path.join(results_dir, "weights", "best.pt")
    if os.path.exists(best_model_path):
        print(f"\nValidating with {best_model_path}...")
        model = YOLO(best_model_path)
        metrics = model.val()
        print(f"\nValidation Results:")
        print(f"  mAP50:    {metrics.box.map50:.4f}")
        print(f"  mAP50-95: {metrics.box.map:.4f}")
        print(f"  Precision: {metrics.box.mp:.4f}")
        print(f"  Recall:    {metrics.box.mr:.4f}")

        names = metrics.names
        for i, (p, r, ap50, ap) in enumerate(zip(metrics.box.p, metrics.box.r, metrics.box.ap50, metrics.box.ap)):
            print(f"  {names[i]:12s}: P={p:.3f} R={r:.3f} mAP50={ap50:.3f} mAP50-95={ap:.3f}")

        print(f"\nBest model: {best_model_path}")
        print(f"Model size: {os.path.getsize(best_model_path) / 1024 / 1024:.1f} MB")
        print(f"Classes: {model.names}")
        print(f"\nDownload with:")
        print(f"  scp -P <PORT> root@<IP>:{best_model_path} models/yolov8_vehicle.pt")

print("\nDone!")
