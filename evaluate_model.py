"""
Quick Model Evaluation Script
Use this to evaluate a trained model on test data
"""

from ultralytics import YOLO
import os
from pathlib import Path

# ============= MODEL SELECTION =============
# Choose which model to use:
# 1. "runs/detect/train/weights/best.pt"  <- Your trained model (best metrics)
# 2. "runs/detect/train/weights/last.pt"  <- Your trained model (last checkpoint)
# 3. "yolov8n.pt" <- Pre-trained on COCO (not custom trained)

MODEL_PATH = "runs/detect/train/weights/best.pt"
DATASET_YAML = "dataset_yolo/data.yaml"
TEST_IMAGES_DIR = "dataset_yolo/test/images"

# Class names (must match data.yaml)
CLASS_NAMES = ['wall', 'chair', 'table', 'people', 'smartphone', 
               'Laptop', 'water purifier', 'refrigerator', 
               'washing machine', 'television']

print("="*70)
print(" 📊 YOLOv8 MODEL EVALUATION")
print("="*70)

# Check if model exists
if not os.path.exists(MODEL_PATH):
    print(f"❌ Model not found: {MODEL_PATH}")
    print("Please train the model first using train_test.py")
    exit()

# ============= LOAD MODEL =============
print(f"\n📦 Loading model: {MODEL_PATH}")
model = YOLO(MODEL_PATH)

# ============= VALIDATE =============
print(f"\n📊 Validating on validation set...")
val_results = model.val(
    data=DATASET_YAML,
    split='val',
    imgsz=640,
    batch=8,
    conf=0.25,
    iou=0.45,
    device=0,  # GPU 0 (or 'cpu')
    verbose=True,
    plots=True
)

print("\n✅ Validation Metrics:")
if hasattr(val_results, 'box'):
    print(f"  mAP50 (mean Average Precision @ IoU=0.5): {val_results.box.map50:.4f}")
    print(f"  mAP50-95 (mean Average Precision @ IoU=0.5-0.95): {val_results.box.map:.4f}")
    
    if hasattr(val_results.box, 'maps'):
        print(f"\n  Per-class mAP50:")
        for i, ap in enumerate(val_results.box.maps):
            print(f"    {CLASS_NAMES[i]:20s}: {ap:.4f}")

# ============= TEST PREDICTIONS =============
print(f"\n🔍 Making predictions on test images: {TEST_IMAGES_DIR}")

test_results = model.predict(
    source=TEST_IMAGES_DIR,
    conf=0.25,
    iou=0.45,
    save=True,
    save_txt=True,
    save_conf=True,
    device=0,
    verbose=False
)

# ============= ANALYZE PREDICTIONS =============
print("\n📈 Prediction Summary:")
total_detections = 0
detections_by_class = {cls: 0 for cls in CLASS_NAMES}

for result in test_results:
    if result.boxes is not None and len(result.boxes) > 0:
        for box in result.boxes:
            class_id = int(box.cls[0])
            detections_by_class[CLASS_NAMES[class_id]] += 1
            total_detections += 1

print(f"  Total detections: {total_detections}")
print(f"  Images analyzed: {len(test_results)}")
if len(test_results) > 0:
    print(f"  Avg detections per image: {total_detections / len(test_results):.2f}")

print(f"\n  Detections by class:")
for cls, count in sorted(detections_by_class.items(), key=lambda x: x[1], reverse=True):
    if count > 0:
        print(f"    {cls:20s}: {count} detections")

# ============= DETAILED ANALYSIS =============
print(f"\n📋 Detailed Results:")
print(f"  Validation results: runs/detect/val/")
print(f"  Predictions: runs/detect/predict/")
print(f"  Metrics saved: runs/detect/val/results.csv")

print("\n" + "="*70)
print(" ✅ EVALUATION COMPLETE")
print("="*70)

print("\n💡 Tips for Improvement:")
print("  1. If mAP is low (<0.5):")
print("     - Collect more training data (100+ images per class)")
print("     - Train for more epochs (100-200)")
print("     - Use larger model (yolov8s, yolov8m)")
print("  2. Check confusion matrix: runs/detect/val/confusion_matrix.png")
print("  3. Review precision-recall curves: runs/detect/val/PR_curve.png")
print("  4. Manual review: runs/detect/predict/ for visual inspection")
