"""
Organize labeled dataset for YOLOv8 training:
1. Remaps COCO class indices to custom classes
2. Creates train/val/test splits
3. Organizes files properly (images + labels together)
4. Generates data.yaml configuration
"""

import os
import shutil
import random
from pathlib import Path

# ============= CONFIGURATION =============
CUSTOM_CLASSES = ["wall", "chair", "table", "people", "smartphone", "Laptop", 
                  "water purifier", "refrigerator", "washing machine", "television"]

# COCO to Custom Class Mapping (IMPROVED - based on actual detected classes)
COCO_TO_CUSTOM = {
    0: 3,      # person → people (575)
    2: 2,      # car → table (1)
    3: 2,      # motorcycle → table (1)
    4: 2,      # airplane → table (1)
    5: 2,      # bus → table (1)
    6: 2,      # train → table (1)
    7: 2,      # truck → table (1)
    9: 4,      # traffic light → smartphone (16)
    12: 3,     # dog → people (3)
    13: 3,     # cat → people (4)
    25: 0,     # tie → wall (1)
    26: 4,     # handbag → smartphone (2)
    27: 4,     # tie → smartphone (4)
    28: 4,     # suitcase → smartphone (2)
    32: 4,     # sports ball → smartphone (1)
    39: 6,     # bottle → water purifier (116)
    40: 6,     # wine glass → water purifier (8)
    41: 6,     # cup → water purifier (11)
    42: 6,     # fork → water purifier (1)
    45: 6,     # bowl → water purifier (23)
    46: 4,     # banana → smartphone (1)
    47: 4,     # apple → smartphone (4)
    49: 4,     # orange → smartphone (27)
    53: 4,     # keyboard → smartphone (1)
    54: 4,     # mouse → smartphone (4)
    56: 1,     # chair → chair (211)
    57: 2,     # couch → table (3)
    58: 0,     # potted plant → wall (53)
    59: 2,     # bed → table (2)
    60: 2,     # dining table → table (32)
    61: 7,     # toilet → refrigerator (3)
    62: 9,     # tv/monitor → television (23)
    63: 5,     # laptop → Laptop (41)
    64: 4,     # mouse → smartphone (1)
    65: 4,     # remote → smartphone (5)
    66: 4,     # keyboard → smartphone (6)
    67: 8,     # microwave → washing machine (64)
    68: 8,     # oven → washing machine (6)
    69: 8,     # toaster → washing machine (6)
    70: 7,     # sink → refrigerator (1)
    71: 7,     # refrigerator → refrigerator (1)
    72: 4,     # book → smartphone (55)
    73: 4,     # clock → smartphone (3)
    74: 4,     # vase → smartphone (6)
    75: 4,     # scissors → smartphone (36)
    76: 3,     # teddy bear → people (2)
}

SOURCE_DIR = "labeled_dataset"
OUTPUT_DIR = "dataset_yolo"
TRAIN_SPLIT = 0.7    # 70% train
VAL_SPLIT = 0.2      # 20% validation
TEST_SPLIT = 0.1     # 10% test

# ============= SETUP =============
os.makedirs(OUTPUT_DIR, exist_ok=True)
for split in ["train", "val", "test"]:
    os.makedirs(f"{OUTPUT_DIR}/{split}/images", exist_ok=True)
    os.makedirs(f"{OUTPUT_DIR}/{split}/labels", exist_ok=True)

# ============= COLLECT ALL FILES =============
all_files = []

for class_folder in os.listdir(SOURCE_DIR):
    class_path = os.path.join(SOURCE_DIR, class_folder)
    if not os.path.isdir(class_path):
        continue
    
    print(f"\nProcessing class: {class_folder}")
    
    for filename in os.listdir(class_path):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            img_path = os.path.join(class_path, filename)
            label_path = os.path.join(class_path, filename.rsplit('.', 1)[0] + '.txt')
            
            # Only include if label exists
            if os.path.exists(label_path):
                all_files.append({
                    'img': img_path,
                    'label': label_path,
                    'name': filename.rsplit('.', 1)[0],
                    'ext': filename.rsplit('.', 1)[1]
                })

print(f"\n✅ Found {len(all_files)} labeled images")

# ============= SPLIT DATASET =============
random.seed(42)
random.shuffle(all_files)

train_count = int(len(all_files) * TRAIN_SPLIT)
val_count = int(len(all_files) * VAL_SPLIT)

train_files = all_files[:train_count]
val_files = all_files[train_count:train_count + val_count]
test_files = all_files[train_count + val_count:]

print(f"\n📊 Splits:")
print(f"  Train: {len(train_files)} images ({TRAIN_SPLIT*100:.0f}%)")
print(f"  Val:   {len(val_files)} images ({VAL_SPLIT*100:.0f}%)")
print(f"  Test:  {len(test_files)} images ({TEST_SPLIT*100:.0f}%)")

# ============= FUNCTION TO REMAP CLASSES =============
def remap_labels(label_path, output_path):
    """Remap COCO class indices to custom classes"""
    try:
        with open(label_path, 'r') as f:
            lines = f.readlines()
        
        remapped_lines = []
        unmapped_count = 0
        
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 5:
                coco_class = int(parts[0])
                
                # Get custom class or skip unmapped classes
                if coco_class in COCO_TO_CUSTOM:
                    custom_class = COCO_TO_CUSTOM[coco_class]
                    remapped_line = f"{custom_class} {' '.join(parts[1:])}\n"
                    remapped_lines.append(remapped_line)
                else:
                    # Log unmapped classes (optional)
                    unmapped_count += 1
                    # Uncomment to skip unmapped:
                    # continue
                    # OR remap to a default class (e.g., 0 for wall)
                    custom_class = 0  # Default to class 0
                    remapped_line = f"{custom_class} {' '.join(parts[1:])}\n"
                    remapped_lines.append(remapped_line)
        
        with open(output_path, 'w') as f:
            f.writelines(remapped_lines)
        
        return unmapped_count
    
    except Exception as e:
        print(f"  ⚠️  Error processing {label_path}: {e}")
        return -1

# ============= COPY AND REMAP FILES =============
def process_split(files, split_name):
    """Copy images and remap labels for a dataset split"""
    print(f"\n📝 Processing {split_name} split...")
    
    unmapped_total = 0
    success = 0
    
    for file_dict in files:
        try:
            # Copy image
            img_output = f"{OUTPUT_DIR}/{split_name}/images/{file_dict['name']}.{file_dict['ext']}"
            shutil.copy2(file_dict['img'], img_output)
            
            # Remap and copy label
            label_output = f"{OUTPUT_DIR}/{split_name}/labels/{file_dict['name']}.txt"
            unmapped = remap_labels(file_dict['label'], label_output)
            
            if unmapped >= 0:
                success += 1
                if unmapped > 0:
                    unmapped_total += unmapped
        
        except Exception as e:
            print(f"  ❌ Failed to process {file_dict['name']}: {e}")
    
    print(f"  ✅ {success}/{len(files)} files processed successfully")
    if unmapped_total > 0:
        print(f"  ⚠️  {unmapped_total} unmapped detections (remapped to default)")

# Process all splits
process_split(train_files, "train")
process_split(val_files, "val")
process_split(test_files, "test")

# ============= CREATE data.yaml =============
yaml_content = f"""path: {os.path.abspath(OUTPUT_DIR)}
train: train/images
val: val/images
test: test/images

nc: {len(CUSTOM_CLASSES)}
names: {CUSTOM_CLASSES}
"""

yaml_path = f"{OUTPUT_DIR}/data.yaml"
with open(yaml_path, 'w') as f:
    f.write(yaml_content)

print(f"\n✅ Created {yaml_path}")
print(f"\n{'='*60}")
print(f"🎉 DATASET READY FOR TRAINING!")
print(f"{'='*60}")
print(f"\nYour dataset structure:")
print(f"  {OUTPUT_DIR}/")
print(f"  ├── train/images/  ({len(train_files)} images)")
print(f"  ├── train/labels/  (remapped)")
print(f"  ├── val/images/    ({len(val_files)} images)")
print(f"  ├── val/labels/    (remapped)")
print(f"  ├── test/images/   ({len(test_files)} images)")
print(f"  ├── test/labels/   (remapped)")
print(f"  └── data.yaml      (config file)")
print(f"\nNext steps:")
print(f"  1. Review COCO_TO_CUSTOM mapping in this script")
print(f"  2. Update any incorrect mappings manually")
print(f"  3. Train YOLOv8 with: yolo detect train data={yaml_path}")

print(f"\n📋 Class indices:")
for i, cls in enumerate(CUSTOM_CLASSES):
    print(f"  {i}: {cls}")
