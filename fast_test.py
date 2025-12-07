# import os
# import torch
# import numpy as np
# import pandas as pd
# from PIL import Image
# from tqdm import tqdm
# from sklearn.metrics import confusion_matrix
# import matplotlib.pyplot as plt
# import seaborn as sns
# from torch.utils.data import Dataset, DataLoader
# import torchvision.transforms as transforms

# from models.Exp_CLIP import ExpCLIP_Test
# from models.clip import clip


# # ============================================================
# # PATHS (same as your setup)
# # ============================================================
# AFFECTNET_IMG_DIR = r"E:\LLM FYP\Exp-CLIP-main\datasets\AffectNet\images"
# AFFECTNET_LABEL_CSV = r"E:\LLM FYP\Exp-CLIP-main\datasets\AffectNet\expression_values_sorted (1).csv"
# CHECKPOINT_PATH = r"E:\LLM FYP\Exp-CLIP-main\myproject_checkpoint\CAERS-MODEL-FINAL.pth"

# RESULT_DIR = r"E:\LLM FYP\Exp-CLIP-main\AffectNet_fast_results"
# os.makedirs(RESULT_DIR, exist_ok=True)


# # ============================================================
# # 1. LOAD CSV (TAKE ONLY FIRST 2000)
# # ============================================================
# df = pd.read_csv(AFFECTNET_LABEL_CSV)
# df = df.head(2000)   # <--- FAST TEST LIMIT

# print("Using FAST TEST size:", len(df))


# # ============================================================
# # DATASET
# # ============================================================
# class AffectNetDataset(Dataset):
#     def __init__(self, img_dir, df):
#         self.img_dir = img_dir
#         self.df = df

#     def __len__(self):
#         return len(self.df)

#     def __getitem__(self, idx):
#         row = self.df.iloc[idx]
#         img_name = row["image"]
#         label = row["expression_value"]

#         path = os.path.join(self.img_dir, img_name)

#         try:
#             img = Image.open(path).convert("RGB")
#         except:
#             print("[WARNING] bad image:", img_name)
#             img = Image.new("RGB", (224, 224), (0, 0, 0))

#         img = transform(img)
#         return img, idx, label


# # Transform
# transform = transforms.Compose([
#     transforms.Resize((224, 224)),
#     transforms.ToTensor(),
#     transforms.Normalize(
#         (0.48145466, 0.4578275, 0.40821073),
#         (0.26862954, 0.26130258, 0.27577711),
#     )
# ])

# dataset = AffectNetDataset(AFFECTNET_IMG_DIR, df)
# loader = DataLoader(dataset, batch_size=64, shuffle=False)


# # True labels
# y_true = df["expression_value"].to_numpy()


# # ============================================================
# # LOAD MODEL
# # ============================================================
# class Args:
#     load_model = "CLIP_B32"

# args = Args()
# device = "cuda" if torch.cuda.is_available() else "cpu"

# model = ExpCLIP_Test(args).to(device)
# state = torch.load(CHECKPOINT_PATH, map_location=device)
# model.load_state_dict(state, strict=False)
# model.eval()


# # ============================================================
# # PROMPTS (8 CLASS PROMPTS)
# # ============================================================
# TEXT_PROMPTS = [
#     "a neutral face",
#     "a happy face",
#     "a sad face",
#     "a surprised face",
#     "a fearful face",
#     "a disgusted face",
#     "an angry face",
#     "a contempt face"
# ]


# # Precompute text features
# with torch.no_grad():
#     tokens = clip.tokenize(TEXT_PROMPTS, truncate=True).to(device)
#     txt_feat = model.clip_model.encode_text(tokens).float()
#     txt_feat = model.projection_head(txt_feat)
#     txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)


# # ============================================================
# # RUN FAST TEST
# # ============================================================
# preds = np.zeros(len(dataset), dtype=int)

# with torch.no_grad():
#     for imgs, idxs, _ in tqdm(loader, desc="FAST Testing 2k"):
#         imgs = imgs.to(device)

#         img_feat = model.clip_model.encode_image(imgs).float()
#         img_feat = model.projection_head(img_feat)
#         img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)

#         logit_scale = model.clip_model.logit_scale.exp()
#         logits = logit_scale * img_feat @ txt_feat.T

#         preds[idxs] = torch.argmax(logits, dim=1).cpu().numpy()


# # ============================================================
# # METRICS (UAR/WAR)
# # ============================================================
# cm = confusion_matrix(y_true, preds)
# recalls = [(cm[i,i] / cm[i].sum()) if cm[i].sum()>0 else 0 for i in range(8)]
# UAR = np.mean(recalls) * 100
# WAR = np.trace(cm) / np.sum(cm) * 100

# print("\n======== FAST 2K AffectNet Test ========")
# print(f"UAR: {UAR:.2f}%")
# print(f"WAR: {WAR:.2f}%")
# print("========================================\n")


# # ============================================================
# # SAVE RESULTS
# # ============================================================
# np.save(os.path.join(RESULT_DIR, "preds_2k.npy"), preds)
# np.save(os.path.join(RESULT_DIR, "cm_2k.npy"), cm)

# print("Saved results to:", RESULT_DIR)

# import pandas as pd
# df = pd.read_csv(r"E:\LLM FYP\Exp-CLIP-main\datasets\AffectNet\expression_values_sorted (1).csv")
# print(df.head())
# print(df.columns)

# import numpy as np

# x = np.load(r"E:\LLM FYP\Exp-CLIP-main\datasets\AffectNet\annotations\0_exp.npy")
# print(type(x), x.shape)

# import os

# EXP_DIR = r"E:\LLM FYP\Exp-CLIP-main\datasets\AffectNet\annotations"

# exp_files = [f for f in os.listdir(EXP_DIR) if f.endswith("_exp.npy")]

# print("Total .npy label files:", len(exp_files))
# print("Example:", exp_files[:10])


# import os
# import pandas as pd

# IMG_DIR = r"E:\LLM FYP\Exp-CLIP-main\datasets\AffectNet\images"
# df = pd.read_csv(r"E:\LLM FYP\Exp-CLIP-main\datasets\AffectNet\affectnet_labels.csv")

# missing = []

# for fname in df["filename"]:
#     if not os.path.exists(os.path.join(IMG_DIR, fname)):
#         missing.append(fname)

# print("Missing images:", len(missing))
# print(missing[:20])
import os
import pandas as pd
import os
import pandas as pd

IMG_DIR = r"E:\LLM FYP\Exp-CLIP-main\datasets\AffectNet\images"
df = pd.read_csv(r"E:\LLM FYP\Exp-CLIP-main\datasets\AffectNet\affectnet_labels.csv")

missing = []

for fname in df["filename"]:
    if not os.path.exists(os.path.join(IMG_DIR, fname)):
        missing.append(fname)

print("Missing images:", len(missing))
print(missing[:20])


print("Unique labels:", sorted(df["expression_value"].unique()))