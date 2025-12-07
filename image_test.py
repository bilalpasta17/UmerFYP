# import os

# folder = r"E:\LLM FYP\Exp-CLIP-main\datasets\CAER-S\test\Anger"

# files = os.listdir(folder)
# print("Total files found in Anger:", len(files))

# for f in files[:20]:  # print first 20
#     print(repr(f))
import os
from collections import Counter
from PIL import Image

# Path to your CAER-S test set
base_path = r"E:\LLM FYP\Exp-CLIP-main\datasets\CAER-S"
test_data_file_path = os.path.join(base_path, "test")

classes = sorted(os.listdir(test_data_file_path))
print("✅ Classes found:", classes)

samples = []
for cls in classes:
    cls_dir = os.path.join(test_data_file_path, cls)
    if not os.path.isdir(cls_dir):
        continue
    for fname in os.listdir(cls_dir):
        fpath = os.path.join(cls_dir, fname)
        if os.path.isfile(fpath) and fname.lower().endswith((".png", ".jpg", ".jpeg")):
            samples.append((fpath, cls))

# Count per class
counts = Counter([cls for _, cls in samples])
print("\n📊 Image counts per class:")
for cls in classes:
    print(f"{cls}: {counts.get(cls,0)} images")

# Show a few sample files per class
print("\n🔎 Sample files per class:")
for cls in classes:
    cls_files = [f for f, c in samples if c == cls][:5]
    print(f"{cls}: {cls_files if cls_files else '❌ No valid images found'}")
