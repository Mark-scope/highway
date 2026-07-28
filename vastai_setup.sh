#!/bin/bash
# ============================================================
# VAST.AI TRAINING SCRIPT
# Paste this into the Web Terminal on your Vast.ai instance
# ============================================================

# --- STEP 1: Install dependencies ---
pip install ultralytics gdown -q
echo "Dependencies installed"

# --- STEP 2: Mount Google Drive and download dataset ---
pip install google-auth-oauthlib -q 2>/dev/null

python3 << 'EOF'
import subprocess, os

# Download dataset from Google Drive using gdown
# First, we need to make the folder downloadable
# Go to Google Drive → right-click vehicle_dataset folder → Share → Copy link
# The folder ID is the part after /drive/folders/
# Example: https://drive.google.com/drive/folders/ABC123XYZ
# The ID would be: ABC123XYZ

print("=" * 60)
print("DATASET DOWNLOAD")
print("=" * 60)
print()
print("Do this in a SEPARATE browser tab:")
print("1. Go to https://drive.google.com")
print("2. Right-click your 'vehicle_dataset' folder")
print("3. Click 'Share'")
print("4. Set to 'Anyone with the link' → 'Viewer'")
print("5. Copy the link")
print("6. Paste the FOLDER ID below")
print()
print("The folder ID is the part after /drive/folders/")
print("Example: https://drive.google.com/drive/folders/ABC123XYZ")
print("         → folder ID is ABC123XYZ")
print()

folder_id = input("Paste folder ID here: ").strip()
if not folder_id:
    print("No folder ID provided. Exiting.")
    exit(1)

print(f"\nDownloading from folder: {folder_id}")

# Install gdown
subprocess.run(["pip", "install", "gdown", "-q"], capture_output=True)

# Download entire folder
import gdown
url = f"https://drive.google.com/drive/folders/{folder_id}"
output = "/workspace/vehicle_dataset"
os.makedirs(output, exist_ok=True)

print(f"Downloading to {output}...")
gdown.download_folder(url, output=output, quiet=False)

# Verify
yaml_path = os.path.join(output, "data.yaml")
if os.path.exists(yaml_path):
    print("\n✅ Dataset downloaded successfully!")
    # Show contents
    for root, dirs, files in os.walk(output):
        level = root.replace(output, "").count(os.sep)
        indent = " " * 2 * level
        print(f"{indent}{os.path.basename(root)}/")
        subindent = " " * 2 * (level + 1)
        for file in files[:5]:
            print(f"{subindent}{file}")
        if len(files) > 5:
            print(f"{subindent}... and {len(files) - 5} more files")
else:
    print("\n❌ data.yaml not found. Check the folder ID.")
    print("Contents of output directory:")
    for f in os.listdir(output):
        print(f"  {f}")

EOF

# --- STEP 3: Verify dataset ---
echo ""
echo "=== Dataset Structure ==="
find /workspace/vehicle_dataset -type f | head -20
echo ""
echo "=== Image Counts ==="
echo "Train images: $(ls /workspace/vehicle_dataset/images/train/*.jpg 2>/dev/null | wc -l)"
echo "Val images: $(ls /workspace/vehicle_dataset/images/val/*.jpg 2>/dev/null | wc -l)"
echo ""
echo "=== data.yaml ==="
cat /workspace/vehicle_dataset/data.yaml

# --- STEP 4: Train YOLOv8n ---
echo ""
echo "=========================================="
echo "Starting YOLOv8n training..."
echo "50 epochs, imgsz=640, batch=16"
echo "=========================================="

yolo detect train \
    model=yolov8n.pt \
    data=/workspace/vehicle_dataset/data.yaml \
    epochs=50 \
    imgsz=640 \
    batch=16 \
    device=0 \
    project=/workspace/runs \
    name=vehicle_detection \
    patience=10 \
    save=True \
    save_period=10 \
    workers=4 \
    augment=True \
    mosaic=1.0 \
    mixup=0.1 \
    cache=True

# --- STEP 5: Show results ---
echo ""
echo "=========================================="
echo "Training Complete!"
echo "=========================================="
echo ""
echo "Best model: /workspace/runs/vehicle_detection/weights/best.pt"
echo "Last model: /workspace/runs/vehicle_detection/weights/last.pt"
echo ""
echo "To download the model, run this on YOUR LOCAL machine:"
echo "  scp -P <PORT> root@<INSTANCE_IP>:/workspace/runs/vehicle_detection/weights/best.pt models/yolov8_vehicle.pt"
echo ""
echo "Or use the Vast.ai web terminal to download best.pt"
