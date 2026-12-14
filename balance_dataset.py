import os
import random
import shutil

random.seed(42)  # makes the "random" choice repeatable

DATA_ROOT = "data"
UNUSED_ROOT = "data_unused"


def balance(split):
    class_dirs = {}
    for name in ["apple", "banana"]:
        class_dirs[name] = os.path.join(DATA_ROOT, split, name)

    counts = {name: len(os.listdir(path)) for name, path in class_dirs.items()}
    target = min(counts.values())
    print(f"{split}: before {counts}, keeping {target} per class")

    for name, path in class_dirs.items():
        files = os.listdir(path)
        random.shuffle(files)
        extras = files[target:]

        unused_dir = os.path.join(UNUSED_ROOT, split, name)
        os.makedirs(unused_dir, exist_ok=True)
        for filename in extras:
            shutil.move(os.path.join(path, filename),
                        os.path.join(unused_dir, filename))

    after = {name: len(os.listdir(path)) for name, path in class_dirs.items()}
    print(f"{split}: after  {after}")


balance("train")
balance("test")