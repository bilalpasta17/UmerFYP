import os
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from PIL import Image
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

from models.Exp_CLIP import ExpCLIP_Test
from models.clip import clip

# ===============================
# PATHS
# ===============================
CSV_PATH = r"E:\LLM FYP\Exp-CLIP-main\datasets\AffectNet\affectnet_labels.csv"
IMG_DIR = r"E:\LLM FYP\Exp-CLIP-main\datasets\AffectNet\images"
CHECKPOINT = r"E:\LLM FYP\Exp-CLIP-main\myproject_checkpoint\CAERS-MODEL-FINAL.pth"

SAVE_DIR = r"E:\LLM FYP\Exp-CLIP-main\AffectNet_2k_results"
os.makedirs(SAVE_DIR, exist_ok=True)

df = pd.read_csv(CSV_PATH)

# Limit to first 2000 images
df = df.iloc[:2000]
y_true = df["expression_value"].values

# AffectNet 8 emotions
EMOTIONS = [
    "Neutral", "Happiness", "Sadness", "Surprise",
    "Fear", "Disgust", "Anger", "Contempt"
]

class AffectNetDataset(Dataset):
    def __init__(self, df, transform):
        self.df = df
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(IMG_DIR, row["filename"])
        img = Image.open(img_path).convert("RGB")

        return self.transform(img), idx

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.48145466, 0.4578275, 0.40821073),
        (0.26862954, 0.26130258, 0.27577711)
    )
])

dataset = AffectNetDataset(df, transform)
loader = DataLoader(dataset, batch_size=64, shuffle=False)

# MODEL LOAD
class Args:
    load_model = "CLIP_B32"

args = Args()
device = "cuda" if torch.cuda.is_available() else "cpu"

model = ExpCLIP_Test(args).to(device)
state = torch.load(CHECKPOINT, map_location=device)
model.load_state_dict(state, strict=False)
model.eval()

# TEXT PROMPTS (8 emotions)
PROMPTS = [
    "a neutral facial expression",
    "a happy facial expression",
    "a sad facial expression",
    "a surprised facial expression",
    "a fearful facial expression",
    "a disgusted facial expression",
    "an angry facial expression",
    "a contempt facial expression"
]

# Encode prompts
with torch.no_grad():
    tokens = clip.tokenize(PROMPTS).to(device)
    txt_feat = model.clip_model.encode_text(tokens).float()
    txt_feat = model.projection_head(txt_feat)
    txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)

preds = np.zeros(len(dataset))

with torch.no_grad():
    for imgs, idxs in tqdm(loader, desc="Testing AffectNet 2k"):
        imgs = imgs.to(device)

        img_feat = model.clip_model.encode_image(imgs).float()
        img_feat = model.projection_head(img_feat)
        img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)

        logits = model.clip_model.logit_scale.exp() * (img_feat @ txt_feat.T)
        preds[idxs] = torch.argmax(logits, dim=1).cpu().numpy()

# METRICS
cm = confusion_matrix(y_true, preds)
recalls = [(cm[i,i] / cm[i].sum()) if cm[i].sum() > 0 else 0 for i in range(8)]
UAR = np.mean(recalls) * 100
WAR = np.trace(cm) / np.sum(cm) * 100

print("===== 2K RESULTS =====")
print("UAR:", UAR)
print("WAR:", WAR)

# SAVE CONFUSION MATRIX
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, cmap="Blues", fmt="d",
            xticklabels=EMOTIONS, yticklabels=EMOTIONS)
plt.title(f"AffectNet 2K | UAR={UAR:.2f} WAR={WAR:.2f}")
plt.savefig(os.path.join(SAVE_DIR, "AffectNet_2k_CM.png"))
plt.close()

np.save(os.path.join(SAVE_DIR, "preds.npy"), preds)
np.save(os.path.join(SAVE_DIR, "cm.npy"), cm)

print("Saved results to:", SAVE_DIR)
