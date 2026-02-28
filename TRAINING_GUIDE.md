# 🚀 YOLOv8 Training & Testing Guide

## Quick Start (4 Steps)

### Step 1: TRAIN THE MODEL
```bash
python train_test.py
```
This will:
- Train YOLOv8 on your dataset_yolo/ folder
- Validate during training
- Save best model to: `runs/detect/train/weights/best.pt`
- Generate training plots and metrics

**Expected output:** Results in `runs/detect/train/` folder
- `best.pt` - Best model (use this!)
- `last.pt` - Last checkpoint
- `results.csv` - Training metrics
- Plots showing: loss, accuracy, confusion matrix, etc.

---

### Step 2: EVALUATE THE MODEL
```bash
python evaluate_model.py
```
This will:
- Calculate mAP (mean Average Precision) on validation set
- Test on test images
- Show per-class performance
- Generate evaluation plots

**Key metrics to watch:**
- mAP50: Should be >0.5 for decent performance
- mAP50-95: Standard evaluation metric (>0.3 is good)

---

### Step 3: MAKE PREDICTIONS
```bash
python inference.py
```
This will:
- Run predictions on test images
- Show detections with confidence scores
- Interactive mode to test on ANY image
- Save visualizations with bounding boxes

---

### Step 4: USE MODEL IN YOUR CODE
```python
from ultralytics import YOLO

model = YOLO("runs/detect/train/weights/best.pt")

# On image
result = model.predict("image.jpg", conf=0.25)

# On folder
results = model.predict("folder_with_images/", conf=0.25)

# On video
results = model.predict("video.mp4", conf=0.25)

# Extract detections
for r in results:
    for box in r.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        print(f"Detected: {class_id} with {confidence:.2%} confidence")
```

---

## Understanding the Results

### Training Metrics (results.csv)
```
box_loss      - Bounding box localization loss (↓ lower is better)
cls_loss      - Classification loss (↓ lower is better)
dfl_loss      - Distribution focal loss (↓ lower is better)
metrics/mAP50 - Mean Average Precision @ IoU=0.5 (↑ higher is better)
metrics/mAP50-95 - Standard mAP (↑ higher is better)
```

### Confusion Matrix
Shows which classes are being confused:
- Diagonal = correct predictions ✓
- Off-diagonal = mistakes (e.g., chair detected as table)

### PR Curve (Precision-Recall)
- Area under curve = better performance
- Shows trade-off between precision and recall

---

## If Performance is Poor...

### Problem 1: Low mAP (<0.3)
**Solution:**
```bash
# Train longer
epochs=200  # in train_test.py

# Use larger model
MODEL_NAME = "yolov8s"  # small (faster than medium)
# or yolov8m, yolov8l, yolov8x

# Increase data
# Collect more training images (100+ per class)
# Run auto_label.py with lower confidence threshold (0.2 instead of 0.4)

# Use better hyperparameters
BATCH_SIZE = 16  # Larger batch size
learning_rate = 0.001  # Custom learning rate
```

### Problem 2: Overfitting (high train mAP, low val mAP)
**Solution:**
- Increase training data
- Add more augmentation
- Use smaller model (yolov8n is already small)
- Increase dropout/regularization

### Problem 3: Underfitting (low both train and val mAP)
**Solution:**
- Train for more epochs
- Use larger model
- Improve image quality
- Increase training samples

---

## File Structure Reference
```
d:\FRP\
├── auto_label.py              (Initial auto-labeling with COCO)
├── copy_labels.py             (Link images with generated labels)
├── organize_dataset.py        (Create train/val/test splits)
├── coco_mapping.py           (COCO class mappings)
│
├── train_test.py             (🚀 MAIN: Train model)
├── evaluate_model.py         (📊 Test and evaluate)
├── inference.py              (🔍 Make predictions)
│
├── dataset_yolo/             (Your organized dataset)
│   ├── train/
│   │   ├── images/  (51 images)
│   │   └── labels/  (51 .txt files)
│   ├── val/
│   │   ├── images/  (14 images)
│   │   └── labels/  (14 .txt files)
│   ├── test/
│   │   ├── images/  (8 images)
│   │   └── labels/  (8 .txt files)
│   └── data.yaml    (Configuration file)
│
├── yolov8n.pt               (Pre-trained YOLO weights)
│
└── runs/
    └── detect/
        ├── train/           (Training results)
        │   ├── weights/
        │   │   ├── best.pt  (✅ Best model - use this!)
        │   │   └── last.pt
        │   ├── results.csv
        │   └── *.png        (Training plots)
        ├── val/             (Validation results)
        │   ├── confusion_matrix.png
        │   └── *.png
        └── predict/         (Inference results)
            ├── images/      (Predicted images with boxes)
            └── labels/      (Prediction txt files)
```

---

## Class Indices

Your 10 custom classes (mapped from COCO):
```
0: wall                    (backgrounds, walls)
1: chair                   (chairs, seats)
2: table                   (tables, desks)
3: people                  (persons, animals)
4: smartphone              (small objects, phones)
5: Laptop                  (laptops, computers)
6: water purifier          (bottles, cups, dishes)
7: refrigerator            (large appliances)
8: washing machine         (kitchen appliances)
9: television              (tvs, monitors)
```

---

## Command Line Training (Alternative)

Instead of `train_test.py`, you can use command line directly:

```bash
# Train
yolo detect train data=dataset_yolo/data.yaml model=yolov8n.pt epochs=50 imgsz=640 batch=8 device=0

# Validate
yolo detect val model=runs/detect/train/weights/best.pt data=dataset_yolo/data.yaml device=0

# Predict
yolo detect predict model=runs/detect/train/weights/best.pt source=dataset_yolo/test/images device=0

# Export
yolo detect export model=runs/detect/train/weights/best.pt format=onnx
```

---

## Performance Benchmarks

Expected performance with your data (73 images):
| Model | Speed | mAP50 | GPU Memory |
|-------|-------|-------|------------|
| yolov8n (nano) | ⚡ Fastest | ~0.2-0.3 | 1GB |
| yolov8s (small) | ⚡ Fast | ~0.3-0.4 | 2GB |
| yolov8m (medium) | ⏱️ Normal | ~0.4-0.5 | 3GB |
| yolov8l (large) | 🐢 Slow | ~0.5-0.6 | 5GB |

⚠️ **Note:** With only 73 training images, expect lower performance.
Ideal: 100-500+ images per class

---

## Troubleshooting

### Error: "CUDA out of memory"
```bash
# Reduce batch size in train_test.py
BATCH_SIZE = 4  # Was 8
```

### Model not improving after training
```python
# Try different starting checkpoint
model = YOLO("yolov8m.pt")  # Larger model
# Or increase training data significantly
```

### Predictions on new images are bad
```python
# Lower confidence threshold to catch more objects
model.predict("image.jpg", conf=0.15)  # Was 0.25
```

---

## Next Steps

1. ✅ Run `train_test.py` to train your model
2. ✅ Check results in `runs/detect/train/results.csv`
3. ✅ Run `evaluate_model.py` to see performance
4. ✅ Use `inference.py` to test on new images
5. 📈 If mAP is low, collect more data and retrain
6. 🚀 Deploy `best.pt` model to your application

Good luck! 🎯
