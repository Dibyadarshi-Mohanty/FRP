from ultralytics import YOLO
import os
import shutil

# Load pretrained YOLO model
model = YOLO("yolov8n.pt")

DATASET_DIR = "dataset"
OUTPUT_DIR = "labeled_dataset"

# classes from COCO we want
TARGET_CLASSES = ["wall", "chair", "table", "people" , "smartphone" , "Laptop" , "water purifier" , "refrigerator" , "washing machine" , "television"]

os.makedirs(OUTPUT_DIR, exist_ok=True)

for class_folder in os.listdir(DATASET_DIR):

    input_path = os.path.join(DATASET_DIR, class_folder)
    output_path = os.path.join(OUTPUT_DIR, class_folder)

    os.makedirs(output_path, exist_ok=True)

    # Copy images first
    for img in os.listdir(input_path):
        shutil.copy(
            os.path.join(input_path, img),
            os.path.join(output_path, img)
        )

    print(f"Processing {class_folder}...")

    # Run detection + save labels
    model.predict(
        source=output_path,
        save=False,
        save_txt=True,     # ⭐ creates YOLO label files
        conf=0.4
    )

print("✅ Auto labeling completed!")