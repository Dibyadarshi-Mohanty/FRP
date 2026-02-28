"""
Simple Inference Script - Run predictions on images
"""

from ultralytics import YOLO
import cv2
import os
from pathlib import Path

# ============= CONFIGURATION =============
MODEL_PATH = "runs/detect/train/weights/best.pt"  # Your trained model
CONFIDENCE = 0.25  # Detection confidence threshold
IOU_THRESHOLD = 0.45  # IoU threshold for overlapping boxes

CLASS_NAMES = ['wall', 'chair', 'table', 'people', 'smartphone', 
               'Laptop', 'water purifier', 'refrigerator', 
               'washing machine', 'television']

print("="*70)
print(" 🔍 YOLOv8 INFERENCE")
print("="*70)

# Load model
if not os.path.exists(MODEL_PATH):
    print(f"❌ Model not found: {MODEL_PATH}")
    print("Train the model first using train_test.py")
    exit()

print(f"\n📦 Loading model: {MODEL_PATH}")
model = YOLO(MODEL_PATH)

# ============= METHOD 1: PREDICT ON FOLDER =============
print("\n" + "-"*70)
print("METHOD 1: Predict on all images in a directory")
print("-"*70)

IMAGE_FOLDER = "dataset_yolo/test/images"  # Change this path

if os.path.exists(IMAGE_FOLDER):
    print(f"\n📁 Running inference on images in: {IMAGE_FOLDER}")
    
    results = model.predict(
        source=IMAGE_FOLDER,
        conf=CONFIDENCE,
        iou=IOU_THRESHOLD,
        save=True,  # Save predicted images
        save_txt=True,  # Save prediction labels
        save_conf=True,
        device=0,  # GPU 0, or 'cpu'
        verbose=True
    )
    
    print(f"\n✅ Predictions saved to: runs/detect/predict/")
    print(f"   Check the folder for images with bounding boxes")

# ============= METHOD 2: PREDICT ON SINGLE IMAGE =============
print("\n" + "-"*70)
print("METHOD 2: Predict on a single image")
print("-"*70)

SINGLE_IMAGE = "dataset_yolo/test/images/000001.jpg"

if os.path.exists(SINGLE_IMAGE):
    print(f"\n📸 Analyzing: {SINGLE_IMAGE}")
    
    result = model.predict(
        source=SINGLE_IMAGE,
        conf=CONFIDENCE,
        iou=IOU_THRESHOLD,
        save=False,
        verbose=False
    )[0]
    
    # Parse results
    print(f"\n🎯 Detections:")
    if result.boxes is not None and len(result.boxes) > 0:
        for i, box in enumerate(result.boxes, 1):
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0]
            
            print(f"\n  Detection {i}:")
            print(f"    Class: {CLASS_NAMES[class_id]}")
            print(f"    Confidence: {confidence:.2%}")
            print(f"    Coordinates: ({int(x1)}, {int(y1)}) to ({int(x2)}, {int(y2)})")
    else:
        print("  ❌ No objects detected")
else:
    print(f"❌ Image not found: {SINGLE_IMAGE}")

# ============= METHOD 3: PREDICT ON VIDEO (Optional) =============
print("\n" + "-"*70)
print("METHOD 3: Predict on video (optional)")
print("-"*70)

VIDEO_PATH = None  # Change to your video path, e.g., "video.mp4"

if VIDEO_PATH and os.path.exists(VIDEO_PATH):
    print(f"\n🎥 Running inference on video: {VIDEO_PATH}")
    
    results = model.predict(
        source=VIDEO_PATH,
        conf=CONFIDENCE,
        iou=IOU_THRESHOLD,
        save=True,
        device=0,
        verbose=True
    )
    
    print(f"✅ Video with predictions saved to: runs/detect/predict/")
else:
    print("(No video specified. Uncomment VIDEO_PATH to use)")

# ============= INTERACTIVE MODE =============
print("\n" + "-"*70)
print("Interactive mode - Enter image path to analyze")
print("-"*70)

while True:
    print("\n" + "="*70)
    image_path = input("\n📁 Enter image path (or 'quit' to exit): ").strip()
    
    if image_path.lower() == 'quit':
        print("👋 Exiting...")
        break
    
    if not os.path.exists(image_path):
        print(f"❌ File not found: {image_path}")
        continue
    
    print(f"\n🔍 Analyzing: {image_path}")
    
    result = model.predict(
        source=image_path,
        conf=CONFIDENCE,
        iou=IOU_THRESHOLD,
        save=False,
        verbose=False
    )[0]
    
    print(f"\n🎯 Detections:")
    if result.boxes is not None and len(result.boxes) > 0:
        for i, box in enumerate(result.boxes, 1):
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            
            print(f"  {i}. {CLASS_NAMES[class_id]:20s} - {confidence:.2%} confidence")
    else:
        print("  ❌ No objects detected")
