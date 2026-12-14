import os
import shutil

print(os.path.exists("merge_dataset.py"))

FRUITS_360_ROOT = "/home/srijan/Downloads/fruits-360_100x100/fruits-360"

OUTPUT_ROOT = "data"

CLASSES = {"apple": "Apple", "banana": "Banana"}

def merge_split(source_split, dest_split):
    source_path = os.path.join(FRUITS_360_ROOT, source_split)
    for clean_name, prefix in CLASSES.items():
        dest_dir = os.path.join(OUTPUT_ROOT, dest_split, clean_name)
        os.makedirs(dest_dir, exist_ok=True)
        count = 0
        for folder in os.listdir(source_path):
            folder_path = os.path.join(source_path, folder)
            if folder.startswith(prefix) and os.path.isdir(folder_path):
                for filename in os.listdir(folder_path):
                    src = os.path.join(folder_path, filename)
                    if os.path.isfile(src):
                        new_name = f"{folder}_{filename}".replace(" ", "_")
                        shutil.copy2(src, os.path.join(dest_dir, new_name))
                        count += 1
        print(f"{dest_split}/{clean_name}: copied {count} images")

merge_split("Training", "train")
merge_split("Test", "test")