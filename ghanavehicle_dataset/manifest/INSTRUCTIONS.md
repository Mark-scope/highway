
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
