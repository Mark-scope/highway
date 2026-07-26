"""
Ghanaian Vehicle Dataset Creator
Creates dataset structure for YOLO traffic monitoring
"""

import json
from pathlib import Path

GHANA_VEHICLE_CLASSES = {
    "0": "car",
    "1": "motorcycle",
    "2": "trotto",
    "3": "bus",
    "4": "pickup",
    "5": "truck",
    "6": "tanker",
    "7": "fusi",
}


def main():
    print("Car Ghanaian Vehicle Dataset Creator")
    print("=" * 60)
    print()
    print("This creates dataset structure for YOLO traffic monitoring that detects Ghanaian vehicles and traffic violations")
    print()
    
    output_dir = Path("ghanavehicle_dataset")
    output_dir.mkdir(exist_ok=True)
    
    (output_dir / "images").mkdir(exist_ok=True)
    (output_dir / "labels").mkdir(exist_ok=True)
    (output_dir / "manifest").mkdir(exist_ok=True)
    
    yaml_content = f"""# Ghanaian Vehicle Dataset Configuration
nc: {len(GHANA_VEHICLE_CLASSES)}
names: {json.dumps(list(GHANA_VEHICLE_CLASSES.values()), indent=2)}

train: images
test: images
val: images

imgsz: 640
batch: 16
cache: false
"""
    
    with open(output_dir / "manifest" / "data.yaml", 'w') as f:
        f.write(yaml_content)
    
    description = {
        "description": "Ghanaian vehicle images for traffic monitoring",
        "ghana_specific": ["trotto", "okada", "fusi"],
        "note": "Focus on Ghana-specific vehicles"
    }
    
    with open(output_dir / "manifest" / "dataset_description.json", 'w') as f:
        json.dump(description, f, indent=2)
    
    instructions = """
# How to Collect and Label Ghanaian Vehicle Data

Collect Ghanaian vehicle images like:
- trotto buses
- okada taxis
- pickup trucks
- regular buses
- trucks

Steps:
1. Download images from Google Images (search: 'trotto Ghana', 'okada Ghana', etc.)
2. Save to ghanavehicle_dataset/images/
3. Label using YOLO tools (LabelImg, CVAT, Roboflow)
4. Save .txt files to ghanavehicle_dataset/labels/

Label format: class_id x_center y_center width height

Training:
python train.py --data=manifest/data.yaml --epochs 50
"""
    
    instructions_path = output_dir / "manifest" / "INSTRUCTIONS.md"
    with open(instructions_path, 'w') as f:
        f.write(instructions)
    
    print(f"Dataset created at: {output_dir}")
    print()
    print("Directory contents:")
    print("  ghanavehicle_dataset/")
    print("  |-- images/          <-- Your Ghanaian vehicle images")
    print("  |-- labels/          <-- YOLO annotation .txt files")
    print("  |-- manifest/        <-- Configuration and metadata")
    print()
    print("Ghana-Specific Vehicle Classes:")
    for class_id, class_name in GHANA_VEHICLE_CLASSES.items():
        print(f"  {class_id}: {class_name}")
    print()
    print("Next Steps:")
    print("1. Download Ghanaian vehicle images (Google Images)")
    print("2. Extract to ghanavehicle_dataset/images/")
    print("3. Use YOLO tools to label images")
    print("4. Save .txt files to ghanavehicle_dataset/labels/")
    print("5. Run training: python train.py --data=manifest/data.yaml")


if __name__ == "__main__":
    main()