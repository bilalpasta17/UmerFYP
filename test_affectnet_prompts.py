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


# ============================================================
# PATHS (YOU SAID ALL ARE CORRECT)
# ============================================================
IMG_DIR = r"E:\LLM FYP\Exp-CLIP-main\datasets\AffectNet\images"
CSV_PATH = r"E:\LLM FYP\Exp-CLIP-main\datasets\AffectNet\affectnet_labels.csv"
CHECKPOINT = r"E:\LLM FYP\Exp-CLIP-main\myproject_checkpoint\CAERS-MODEL-FINAL.pth"
RESULT_DIR = r"E:\LLM FYP\Exp-CLIP-main\AffectNet_results"

os.makedirs(RESULT_DIR, exist_ok=True)

# ============================================================
# EMOTIONS 0–7
# ============================================================
EMOTIONS = [
    "Neutral", "Happy", "Sad", "Surprise",
    "Fear", "Disgust", "Anger", "Contempt"
]

# ============================================================
# PROMPTS
# ============================================================
PROMPTS = {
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
        "an expression of a contemptuous face"
    ],

    "A Photo of A Face with An Expression of Name": [
        "a photo of a face with a neutral expression",
        "a photo of a face with a happy expression",
        "a photo of a face with a sad expression",
        "a photo of a face with a surprised expression",
        "a photo of a face with a fearful expression",
        "a photo of a face with a disgusted expression",
        "a photo of a face with an angry expression",
        "a photo of a face with a contempt expression"
    ],

    "Expression Ensemble Five": [
        "a face showing neutral emotion, calm, blank",
        "a face showing happiness, smiling",
        "a face showing sadness, downcast eyes",
        "a face showing surprise, wide eyes",
        "a face showing fear, tense face",
        "a face showing disgust, scrunched nose",
        "a face showing anger, tense jaw",
        "a face showing contempt, corner lip raised"
    ],

    "Expression Ensemble Ten": [
        "a person showing a neutral expression",
        "a person smiling happily",
        "a person looking sad",
        "a person showing surprise",
        "a person showing fear",
        "a person showing disgust",
        "a person showing anger",
        "a person showing contempt"
    ]
}


# ============================================================
# DATASET
# ============================================================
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


# ============================================================
# TRANSFORM
# ============================================================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.48145466, 0.4578275, 0.40821073),
        (0.26862954, 0.26130258, 0.27577711)
    )
])


# ============================================================
# LOAD DATA
# ============================================================
df = pd.read_csv(CSV_PATH)
dataset = AffectNetDataset(df, IMG_DIR, transform)
loader = DataLoader(dataset, batch_size=64, shuffle=False)


# ============================================================
# LOAD MODEL
# ============================================================
class Args:
    load_model = "CLIP_B32"
    batch_size = 64

args = Args()
device = "cuda" if torch.cuda.is_available() else "cpu"

model = ExpCLIP_Test(args).to(device)
state = torch.load(CHECKPOINT, map_location=device)
model.load_state_dict(state, strict=False)
model.eval()


# ============================================================
# METRICS
# ============================================================
def compute_metrics(true, pred):
    cm = confusion_matrix(true, pred)
    recalls = [(cm[i, i] / cm[i].sum()) if cm[i].sum() > 0 else 0 for i in range(8)]
    UAR = np.mean(recalls) * 100
    WAR = np.trace(cm) / np.sum(cm) * 100
    return UAR, WAR, cm


# ============================================================
# TEST FUNCTION
# ============================================================
def test_prompt(prompt_name, text_list):

    print("\n********************************************************************")
    print(f"************ Zero-shot Prompt Type: {prompt_name}")

    safe = prompt_name.replace(" ", "_")
    save_dir = os.path.join(RESULT_DIR, safe)
    os.makedirs(save_dir, exist_ok=True)

    # ENCODE TEXT
    with torch.no_grad():
        tokens = clip.tokenize(text_list, truncate=True).to(device)
        txt_feat = model.clip_model.encode_text(tokens).float()
        txt_feat = model.projection_head(txt_feat)
        txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)

    preds = np.zeros(len(dataset), dtype=int)
    y_true = df["expression_value"].to_numpy()

    # LOOP
    for imgs, idxs, _ in tqdm(loader, desc=f"Testing {prompt_name}"):
        imgs = imgs.to(device)

        with torch.no_grad():
            img_feat = model.clip_model.encode_image(imgs).float()
            img_feat = model.projection_head(img_feat)
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)

            logit_scale = model.clip_model.logit_scale.exp()
            logits = logit_scale * img_feat @ txt_feat.T

            preds[idxs] = torch.argmax(logits, dim=1).cpu().numpy()

    # METRICS
    UAR, WAR, cm = compute_metrics(y_true, preds)

    print(f"UAR/WAR: {UAR:.2f} / {WAR:.2f}")
    print("********************************************************************")

    # SAVE
    np.save(os.path.join(save_dir, "preds.npy"), preds)
    np.save(os.path.join(save_dir, "cm.npy"), cm)

    # CM PLOT
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, cmap="Blues", fmt="d",
                xticklabels=EMOTIONS, yticklabels=EMOTIONS)
    plt.title(f"{prompt_name}\nUAR={UAR:.2f} WAR={WAR:.2f}")
    plt.savefig(os.path.join(save_dir, "CM.png"))
    plt.close()

    # append to report
    with open(os.path.join(RESULT_DIR, "REPORT.txt"), "a", encoding="utf-8") as f:
        f.write("\n********************************************************************\n")
        f.write(f"************ Zero-shot Prompt Type: {prompt_name}\n")
        f.write(f"UAR/WAR: {UAR:.2f} / {WAR:.2f}\n")
        f.write("********************************************************************\n")


# ============================================================
# MENU
# ============================================================
print("\nChoose prompt:\n")
print("1) Class Name")
print("2) An Expression of Name")
print("3) A Photo of A Face with An Expression of Name")
print("4) Expression Ensemble Five")
print("5) Expression Ensemble Ten")
print("6) Run ALL")

choice = input("\nEnter choice: ").strip()

mapping = {
    "1": "Class Name",
    "2": "An Expression of Name",
    "3": "A Photo of A Face with An Expression of Name",
    "4": "Expression Ensemble Five",
    "5": "Expression Ensemble Ten",
}

if choice in mapping:
    p = mapping[choice]
    test_prompt(p, PROMPTS[p])

elif choice == "6":
    for p in PROMPTS:
        test_prompt(p, PROMPTS[p])

else:
    print("Invalid choice.")
