import os
import torch
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

from models.Exp_CLIP import ExpCLIP_Test
from models.clip import clip  # tokenizer


# ============================================================
# PATHS (CHANGE THESE ONLY)
# ============================================================
AFFECTNET_IMG_DIR = r"E:\LLM FYP\Exp-CLIP-main\datasets\AffectNet\images"
AFFECTNET_LABEL_CSV = r"E:\LLM FYP\Exp-CLIP-main\datasets\AffectNet\expression_values_sorted (1).csv"
CHECKPOINT_PATH = r"E:\LLM FYP\Exp-CLIP-main\myproject_checkpoint\CAERS-MODEL-FINAL.pth"

RESULT_DIR = r"E:\LLM FYP\Exp-CLIP-main\AffectNet_results"
os.makedirs(RESULT_DIR, exist_ok=True)


# ============================================================
# LABELS
# ============================================================
EMOTIONS = [
    "Neutral",
    "Happy",
    "Sad",
    "Surprise",
    "Fear",
    "Disgust",
    "Anger",
    "Contempt",
]


# ============================================================
# LOAD CSV
# ============================================================
df = pd.read_csv(AFFECTNET_LABEL_CSV)
df["image"] = df["image"].astype(str)
df["expression_value"] = df["expression_value"].astype(int)

print("Loaded AffectNet annotations:", len(df))


# ============================================================
# DATASET
# ============================================================
class AffectNetDataset(Dataset):
    def __init__(self, root, df, transform):
        self.root = root
        self.df = df
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = row["image"]
        label = row["expression_value"]

        img_path = os.path.join(self.root, img_name)

        try:
            img = Image.open(img_path).convert("RGB")
        except:
            img = Image.new("RGB", (224, 224), (0,0,0))

        if self.transform:
            img = self.transform(img)

        return img, idx, label


# ============================================================
# TRANSFORM
# ============================================================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.48145466, 0.4578275, 0.40821073),
        (0.26862954, 0.26130258, 0.27577711),
    )
])

dataset = AffectNetDataset(AFFECTNET_IMG_DIR, df, transform)
loader = DataLoader(dataset, batch_size=64, shuffle=False)

y_true = df["expression_value"].to_numpy()


# ============================================================
# LOAD MODEL
# ============================================================
class Args:
    load_model = "CLIP_B32"

args = Args()
device = "cuda" if torch.cuda.is_available() else "cpu"

model = ExpCLIP_Test(args).to(device)
state = torch.load(CHECKPOINT_PATH, map_location=device)
model.load_state_dict(state, strict=False)
model.eval()


# ============================================================
# 5 PROMPT SETS (SAME AS ORIGINAL PAPER)
# ============================================================
PROMPT_SETS = {
    "Class Name": [
        "Neutral", "Happy", "Sad", "Surprise",
        "Fear", "Disgust", "Anger", "Contempt"
    ],

    "An Expression of Name": [
        "an expression of a neutral face",
        "an expression of a happy face",
        "an expression of a sad face",
        "an expression of a surprised face",
        "an expression of a fearful face",
        "an expression of a disgusted face",
        "an expression of an angry face",
        "an expression of a contemptuous face",
    ],

    "A Photo of A Face with An Expression of Name": [
        "a photo of a face with a neutral expression",
        "a photo of a face with a happy expression",
        "a photo of a face with a sad expression",
        "a photo of a face with a surprised expression",
        "a photo of a face with a fearful expression",
        "a photo of a face with a disgust expression",
        "a photo of a face with an angry expression",
        "a photo of a face with a contempt expression",
    ],

    "Expression Ensemble Five": [
        "a face showing neutral emotion, calm, blank",
        "a face showing happiness, smiling",
        "a face showing sadness, downcast eyes",
        "a face showing surprise, wide eyes",
        "a face showing fear, tense face",
        "a face showing disgust, scrunched nose",
        "a face showing anger, tense jaw",
        "a face showing contempt, corner lip raised",
    ],

    "Expression Ensemble Ten": [
        "a person showing a neutral expression",
        "a person smiling happily",
        "a person looking sad",
        "a person showing surprise",
        "a person showing fear",
        "a person showing disgust",
        "a person showing anger",
        "a person showing contempt",
    ],
}


# ============================================================
# METRICS
# ============================================================
def compute_metrics(true, pred):
    cm = confusion_matrix(true, pred)
    recalls = [(cm[i, i] / cm[i].sum()) if cm[i].sum() > 0 else 0 for i in range(8)]
    UAR = np.mean(recalls) * 100
    WAR = (np.trace(cm) / np.sum(cm)) * 100
    return UAR, WAR, cm


# ============================================================
# RUN TEST FOR EACH PROMPT
# ============================================================
for prompt_name, prompt_list in PROMPT_SETS.items():

    print(f"\n=== Testing Prompt: {prompt_name} ===")

    # Encode text
    with torch.no_grad():
        tokens = clip.tokenize(prompt_list).to(device)
        txt_feat = model.clip_model.encode_text(tokens)
        txt_feat = model.projection_head(txt_feat)
        txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)

    preds = np.zeros(len(dataset), dtype=int)

    with torch.no_grad():
        for imgs, idxs, _ in tqdm(loader, desc=f"{prompt_name}"):
            imgs = imgs.to(device)

            img_feat = model.clip_model.encode_image(imgs)
            img_feat = model.projection_head(img_feat)
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)

            logit_scale = model.clip_model.logit_scale.exp()
            logits = logit_scale * (img_feat @ txt_feat.T)

            preds[idxs] = torch.argmax(logits, dim=1).cpu().numpy()

    # Metrics
    UAR, WAR, cm = compute_metrics(y_true, preds)

    print(f"UAR: {UAR:.2f} | WAR: {WAR:.2f}")

    # Save results
    safe = prompt_name.replace(" ", "_")
    np.save(os.path.join(RESULT_DIR, f"preds_{safe}.npy"), preds)
    np.save(os.path.join(RESULT_DIR, f"cm_{safe}.npy"), cm)

    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, cmap="Blues", fmt="d",
                xticklabels=EMOTIONS, yticklabels=EMOTIONS)
    plt.title(f"{prompt_name} | UAR={UAR:.2f}, WAR={WAR:.2f}")
    plt.savefig(os.path.join(RESULT_DIR, f"CM_{safe}.png"))
    plt.close()

print("\nAll results saved in:", RESULT_DIR)
