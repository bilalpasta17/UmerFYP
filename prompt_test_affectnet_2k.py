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
from models.clip import clip


IMG_DIR = r"E:\LLM FYP\Exp-CLIP-main\datasets\AffectNet\images"
CSV_PATH = r"E:\LLM FYP\Exp-CLIP-main\datasets\AffectNet\affectnet_labels.csv"
CHECKPOINT = r"E:\LLM FYP\Exp-CLIP-main\myproject_checkpoint\CAERS-MODEL-FINAL.pth"
RESULT_DIR = r"E:\LLM FYP\Exp-CLIP-main\AffectNet_2k_results"

os.makedirs(RESULT_DIR, exist_ok=True)

EMOTIONS = [
    "Neutral", "Happy", "Sad", "Surprise",
    "Fear", "Disgust", "Anger", "Contempt"
]

df = pd.read_csv(CSV_PATH).head(2000)  # only first 2k


class AffectNetDataset(Dataset):
    def __init__(self, df, img_dir, transform):
        self.df = df
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row["filename"])

        try:
            img = Image.open(img_path).convert("RGB")
        except:
            img = Image.new("RGB", (224, 224), (0, 0, 0))

        img = self.transform(img)
        return img, idx, int(row["expression_value"])


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.48145466, 0.4578275, 0.40821073),
        (0.26862954, 0.26130258, 0.27577711)
    )
])

dataset = AffectNetDataset(df, IMG_DIR, transform)
loader = DataLoader(dataset, batch_size=64, shuffle=False)


class Args:
    load_model = "CLIP_B32"
    batch_size = 64

args = Args()
device = "cuda" if torch.cuda.is_available() else "cpu"

model = ExpCLIP_Test(args).to(device)
state = torch.load(CHECKPOINT, map_location=device)
model.load_state_dict(state, strict=False)
model.eval()


prompts = [
    "Neutral", "Happy", "Sad", "Surprise",
    "Fear", "Disgust", "Anger", "Contempt"
]

tokens = clip.tokenize(prompts).to(device)
with torch.no_grad():
    txt_feat = model.clip_model.encode_text(tokens).float()
    txt_feat = model.projection_head(txt_feat)
    txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)


preds = np.zeros(len(dataset), dtype=int)
y_true = df["expression_value"].to_numpy()

for imgs, idxs, _ in tqdm(loader, desc="FAST Testing 2K"):
    imgs = imgs.to(device)

    with torch.no_grad():
        img_feat = model.clip_model.encode_image(imgs).float()
        img_feat = model.projection_head(img_feat)
        img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)

        logit_scale = model.clip_model.logit_scale.exp()
        logits = logit_scale * img_feat @ txt_feat.T

        preds[idxs] = torch.argmax(logits, dim=1).cpu().numpy()


cm = confusion_matrix(y_true, preds)
recalls = [(cm[i, i] / cm[i].sum()) if cm[i].sum() > 0 else 0 for i in range(8)]
UAR = np.mean(recalls) * 100
WAR = np.trace(cm) / np.sum(cm) * 100

print("\n===== 2K RESULTS =====")
print("UAR:", UAR)
print("WAR:", WAR)

os.makedirs(RESULT_DIR, exist_ok=True)
np.save(os.path.join(RESULT_DIR, "preds.npy"), preds)
np.save(os.path.join(RESULT_DIR, "cm.npy"), cm)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, cmap="Blues", fmt="d",
            xticklabels=EMOTIONS, yticklabels=EMOTIONS)
plt.title(f"AffectNet 2K\nUAR={UAR:.2f} WAR={WAR:.2f}")
plt.savefig(os.path.join(RESULT_DIR, "CM.png"))
plt.close()

print("Saved to:", RESULT_DIR)
