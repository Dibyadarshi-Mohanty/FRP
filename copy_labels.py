"""
Match and copy labels from runs/detect/predict4/labels/ to labeled_dataset/
"""

import os
import shutil
from pathlib import Path

LABELED_DATASET = "labeled_dataset"
PREDICTIONS_LABELS = "runs/detect/predict4/labels"

# Collect all images with their paths
image_files = {}
for class_folder in os.listdir(LABELED_DATASET):
    class_path = os.path.join(LABELED_DATASET, class_folder)
    if not os.path.isdir(class_path):
        continue
    
    images = sorted([f for f in os.listdir(class_path) 
                    if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    image_files[class_folder] = images

print("📸 Images found per class:")
total_images = 0
for cls, images in image_files.items():
    print(f"  {cls}: {len(images)} images")
    total_images += len(images)

print(f"\nTotal images: {total_images}")

# Get all available labels
available_labels = sorted([f for f in os.listdir(PREDICTIONS_LABELS) 
                          if f.endswith('.txt')])
print(f"Available labels: {len(available_labels)}")

if len(available_labels) != total_images:
    print(f"\n⚠️  WARNING: {len(available_labels)} labels but {total_images} images!")
    print(f"Some images may not have labels.\n")

# Copy labels to matching image locations
label_idx = 0
copied = 0

for class_folder in sorted(image_files.keys()):
    class_path = os.path.join(LABELED_DATASET, class_folder)
    images = image_files[class_folder]
    
    print(f"\n📁 Processing {class_folder}...")
    
    for img_file in images:
        img_base_name = img_file.rsplit('.', 1)[0]
        
        if label_idx < len(available_labels):
            label_file = available_labels[label_idx]
            src = os.path.join(PREDICTIONS_LABELS, label_file)
            dst = os.path.join(class_path, img_base_name + '.txt')
            
            try:
                shutil.copy2(src, dst)
                copied += 1
                label_idx += 1
                print(f"  ✓ {img_file} → {img_base_name}.txt")
            except Exception as e:
                print(f"  ✗ Error copying label for {img_file}: {e}")
        else:
            print(f"  ⚠️  No label available for {img_file}")

print(f"\n{'='*60}")
print(f"✅ Copied {copied} labels")
print(f"{'='*60}")
print(f"\nNow run: python organize_dataset.py")
