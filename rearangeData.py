import json
import os
from pathlib import Path
import random

DATASET_ROOT = "TLSeRacing"
OUTPUT_BASE = "fsoco-dataset-yolo"

TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Map class names to YOLO class IDs
CLASS_MAP = {
    "blue_cone": 0,
    "yellow_cone": 1,
    "orange_cone": 2,
}

action = "mv"

# Create output directories
for split in ['train', 'val', 'test']:
    Path(os.path.join(OUTPUT_BASE, split, 'images')).mkdir(parents=True, exist_ok=True)
    Path(os.path.join(OUTPUT_BASE, split, 'labels')).mkdir(parents=True, exist_ok=True)

def convert_box(x1, y1, x2, y2, img_w, img_h):
    """Convert XYXY box to YOLO normalized format XYWH."""
    xc = (x1 + x2) / 2.0 / img_w
    yc = (y1 + y2) / 2.0 / img_h
    w  = (x2 - x1) / img_w
    h  = (y2 - y1) / img_h
    return xc, yc, w, h

# Collect all image files
all_files = []
for directory in os.listdir(DATASET_ROOT):
    full_path = os.path.join(DATASET_ROOT, directory)
    
    # THÊM KIỂM TRA LOẠI TRỪ (EXCLUSION CHECK) Ở ĐÂY
    # 1. Bỏ qua nếu không phải là thư mục (ví dụ: các file như rearrangeData.py)
    # 2. Bỏ qua nếu tên thư mục trùng với tên thư mục output
    if not os.path.isdir(full_path) or directory == OUTPUT_BASE:
        continue
    
    # Kiểm tra xem có thư mục 'ann' bên trong thư mục dữ liệu hợp lệ không
    ann_path = os.path.join(full_path, 'ann')
    if not os.path.isdir(ann_path):
        continue
        
    # Duyệt file JSON và thu thập...
    for f in os.listdir(ann_path):
        all_files.append((directory, f))

# Shuffle and split
random.shuffle(all_files)
total = len(all_files)
train_count = int(total * TRAIN_RATIO)
val_count = int(total * VAL_RATIO)

train_files = all_files[:train_count]
val_files = all_files[train_count:train_count + val_count]
test_files = all_files[train_count + val_count:]

# Process each split
splits_data = {
    'train': train_files,
    'val': val_files,
    'test': test_files
}

for split_name, files_list in splits_data.items():
    for directory, f in files_list:
        curr = os.path.join(DATASET_ROOT, directory)

        json_path = os.path.join(curr, 'ann', f)
        with open(json_path, "r") as J:
            data = json.load(J)

        img_w = data["size"]["width"]
        img_h = data["size"]["height"]

        # Image filepath is usually the same name but .jpg or .png
        img_name = f.replace(".json", "")
        img_path = os.path.join(curr, 'img', img_name)

        if not os.path.exists(img_path):
            img_name = f.replace(".json", ".png")
            img_path = os.path.join(curr, 'img', img_name)

        # Skip if image missing
        if not os.path.exists(img_path):
            print(f"Missing image: {img_path}")
            continue

        # Copy image to appropriate split
        out_img = os.path.join(OUTPUT_BASE, split_name, 'images', img_name)
        os.system(f"{action} '{img_path}' '{out_img}'")

        # Create YOLO label file in appropriate split
        label_file = os.path.join(OUTPUT_BASE, split_name, 'labels', img_name.replace(".jpg", ".txt").replace(".png", ".txt"))

        with open(label_file, "w") as LF:
            for obj in data["objects"]:
                cls = obj["classTitle"]
                if cls not in CLASS_MAP:
                    continue  # skip unknown classes

                class_id = CLASS_MAP[cls]

                # Box coordinates
                (x1, y1), (x2, y2) = obj["points"]["exterior"]
                xc, yc, w, h = convert_box(x1, y1, x2, y2, img_w, img_h)

                LF.write(f"{class_id} {xc} {yc} {w} {h}\n")

print(f"Conversion complete.")
print(f"Train: {len(train_files)} images")
print(f"Val: {len(val_files)} images")
print(f"Test: {len(test_files)} images")

with open("dataset.yaml", "w") as df:
    df.write(f"path: {OUTPUT_BASE}\n")
    df.write("train: train/images\n")
    df.write("val: val/images\n")
    df.write("test: test/images\n")
    df.write(f"nc: {len(CLASS_MAP)}\n")
    df.write("names: [")
    df.write(", ".join([f'"{k}"' for k in CLASS_MAP.keys()]))
    df.write("]\n")
