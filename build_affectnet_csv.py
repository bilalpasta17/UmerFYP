import os
import numpy as np
import pandas as pd


EXP_DIR = r"E:\LLM FYP\Exp-CLIP-main\datasets\AffectNet\annotations"
IMG_DIR = r"E:\LLM FYP\Exp-CLIP-main\datasets\AffectNet\images"
SAVE_CSV = r"E:\LLM FYP\Exp-CLIP-main\datasets\AffectNet\affectnet_labels.csv"

records = []

for fname in os.listdir(EXP_DIR):
    if fname.endswith("_exp.npy"):
        idx = fname.replace("_exp.npy", "")
        npy_path = os.path.join(EXP_DIR, fname)

        try:
            label = np.load(npy_path, allow_pickle=True).item()  
        except:
            label = np.load(npy_path, allow_pickle=True)
            label = str(label)

        
        label = int(label)

        img_filename = f"{idx}.jpg"

        
        records.append([img_filename, label])

df = pd.DataFrame(records, columns=["filename", "expression_value"])

df.to_csv(SAVE_CSV, index=False)
print("CSV saved to:", SAVE_CSV)
print(df.head())
print("Total records:", len(df))
