from ultralytics import YOLO
import os


# ============= CONFIGURATION =============
DATASET_YAML = "dataset_yolo/data.yaml"
MODEL_NAME = "yolov8n"
EPOCHS = 50
BATCH_SIZE = 2
IMG_SIZE = 416
PATIENCE = 10


def main():

    print("="*70)
    print(" 🚀 YOLOv8 TRAINING & TESTING PIPELINE")
    print("="*70)

    # STEP 1: TRAIN
    print("\n📚 Step 1: Loading YOLOv8 Model...")
    model = YOLO(f"{MODEL_NAME}.pt")

    print("Starting training...")

    results = model.train(
        data=DATASET_YAML,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        patience=PATIENCE,
        device=0,        # GPU
        save=True,
        val=True,
        close_mosaic=10,
        plots=True,
        workers=0,       # Disable multiprocessing on Windows
    )

    print("\n✅ Training Complete!")

    # STEP 2: VALIDATE
    best_model = YOLO("runs/detect/train/weights/best.pt")
    val_results = best_model.val()

    print(f"mAP50: {val_results.box.map50:.3f}")
    print(f"mAP50-95: {val_results.box.map:.3f}")

    # STEP 3: TEST
    test_images_dir = "dataset_yolo/test/images"

    best_model.predict(
        source=test_images_dir,
        conf=0.25,
        iou=0.45,
        save=True,
        save_txt=True,
        save_conf=True,
    )

    print("\n✅ Testing Complete!")

    # STEP 4: EXPORT
    for fmt in ["pt", "onnx"]:
        try:
            best_model.export(format=fmt)
            print(f"✅ Exported {fmt}")
        except Exception as e:
            print(f"❌ Export failed: {e}")


# ⭐ CRITICAL LINE FOR WINDOWS
if __name__ == "__main__":
    main()