from icrawler.builtin import BingImageCrawler
import os
import shutil

classes = ["wall", "chair", "table", "people" , "smartphone" , "Laptop" , "water purifier" , "refrigerator" , "washing machine" , "television"]

for cls in classes:
    save_dir = f"dataset/{cls}"
    os.makedirs(save_dir, exist_ok=True)

    crawler = BingImageCrawler(storage={"root_dir": save_dir})
    crawler.crawl(keyword=cls, max_num=200)

# zip dataset
shutil.make_archive("real_dataset", "zip", "dataset")

print("✅ Real dataset downloaded successfully!")