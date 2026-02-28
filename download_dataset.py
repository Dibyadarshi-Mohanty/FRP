from bing_image_downloader import downloader
import shutil

classes = ["wall", "chair", "table", "people" , "smartphone" , "Laptop" , "water purifier" , "refrigerator" , "washing machine" , "television"]

for cls in classes:
    downloader.download(
        cls,
        limit=200,          # number of real images per class
        output_dir="dataset",
        adult_filter_off=True,
        force_replace=False,
        timeout=60
    )

# Optional: zip dataset
shutil.make_archive("real_dataset", "zip", "dataset")

print("✅ Dataset downloaded and zipped as real_dataset.zip")
