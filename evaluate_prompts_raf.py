import os
import torch
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from models.Exp_CLIP import ExpCLIP_Test
from models.clip import clip
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

# ============================================================
# PATHS (EDIT ONLY THESE)
# ============================================================
RAF_IMG_DIR = r"E:\LLM FYP\Exp-CLIP-main\datasets\CAERS\RAF_original\Image\aligned"
RAF_LABEL_LIST = r"E:\LLM FYP\Exp-CLIP-main\datasets\CAERS\RAF_original\list_patition_label.txt"
CHECKPOINT = r"E:\LLM FYP\Exp-CLIP-main\myproject_checkpoint\CAERS-MODEL-FINAL.pth"

RESULT_ROOT = r"E:\LLM FYP\Exp-CLIP-main\RAF_results"
os.makedirs(RESULT_ROOT, exist_ok=True)

# RAF classes (7)
RAF_MAP = [
    "Surprise",
    "Fear",
    "Disgust",
    "Happy",
    "Sad",
    "Anger",
    "Neutral",
]

# ============================================================
# LOAD RAF LABEL LIST
# ============================================================
def load_raf_labels(txt_path):
    files = []
    labels = []

    with open(txt_path, "r") as f:
        for line in f:
            img, label = line.strip().split()

            # convert train_0001.jpg → train_0001_aligned.jpg
            img = img.replace(".jpg", "_aligned.jpg")
            files.append(img)

            labels.append(int(label) - 1)

    return files, np.array(labels)


raf_files, y_true = load_raf_labels(RAF_LABEL_LIST)
print("Loaded RAF samples:", len(raf_files))


# ============================================================
# DATASET
# ============================================================
class RAFDataset(Dataset):
    def __init__(self, root, file_list, transform):
        self.root = root
        self.file_list = file_list
        self.transform = transform

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        path = os.path.join(self.root, self.file_list[idx])
        try:
            img = Image.open(path).convert("RGB")
        except:
            img = Image.new("RGB", (224, 224), (0, 0, 0))

        return self.transform(img), idx


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.48145466, 0.4578275, 0.40821073),
        (0.26862954, 0.26130258, 0.27577711)
    )
])

dataset = RAFDataset(RAF_IMG_DIR, raf_files, transform)
loader = DataLoader(dataset, batch_size=64, shuffle=False)


# ============================================================
# MODEL LOADING
# ============================================================
class Args:
    load_model = "CLIP_B32"

args = Args()
device = "cuda" if torch.cuda.is_available() else "cpu"

model = ExpCLIP_Test(args).to(device)
state = torch.load(CHECKPOINT, map_location=device)
model.load_state_dict(state, strict=False)
model.eval()

# ============================================================
# FIVE PROMPT SETS (EXACTLY AS THE PAPER)
# ============================================================

PROMPTS = {
    "Class Name": [
        "surprise", "fear", "disgust",
        "happy", "sad", "anger", "neutral"
    ],

    "An Expression of Name": [
        "an expression of a surprised face",
        "an expression of a fearful face",
        "an expression of a disgusted face",
        "an expression of a happy face",
        "an expression of a sad face",
        "an expression of an angry face",
        "an expression of a neutral face",
    ],

    "A Photo of A Face with An Expression of Name": [
        "a photo of a face with a surprised expression",
        "a photo of a face with a fearful expression",
        "a photo of a face with a disgusted expression",
        "a photo of a face with a happy expression",
        "a photo of a face with a sad expression",
        "a photo of a face with an angry expression",
        "a photo of a face with a neutral expression",
    ],

    "Expression Ensemble Five": [
        "a face showing surprise, wide eyes, open mouth",
        "a face showing fear, tense muscles, raised eyebrows",
        "a face showing disgust, scrunched nose, raised upper lip",
        "a face showing happiness, smiling, bright eyes",
        "a face showing sadness, downcast eyes, frown",
        "a face showing anger, tight jaw, furrowed brows",
        "a face showing neutral emotion, calm expression",
    ],

    "Expression Ensemble Ten": [
        "a person showing surprise with wide eyes and raised eyebrows",
        "a person showing fear with tense facial muscles and big eyes",
        "a person showing disgust with a wrinkled nose and raised lip",
        "a person smiling happily with joyful facial expression",
        "a person looking sad with a frown and lowered eyebrows",
        "a person showing anger with clenched jaw and intense eyes",
        "a person with a completely neutral facial expression",
    ],
}


# ============================================================
# METRICS FUNCTION
# ============================================================
def compute_metrics(true, pred):
    cm = confusion_matrix(true, pred)
    recalls = [(cm[i, i] / cm[i].sum() if cm[i].sum() > 0 else 0) for i in range(7)]
    UAR = np.mean(recalls) * 100
    WAR = np.trace(cm) / np.sum(cm) * 100
    return UAR, WAR, cm


# ============================================================
# RUN TEST FOR ONE PROMPT SET
# ============================================================
def test_prompt(prompt_name, text_list):

    print("\n**************************************************************************")
    print(f"Zero-shot Prompt Type: {prompt_name}")  # formatting same as paper
    print("******************** Static FER Zero-shot Performance ********************")
    print("************************* RAFDB")

    # TEXT FEATURES
    with torch.no_grad():
        tokens = clip.tokenize(text_list).to(device)
        txt_feat = model.clip_model.encode_text(tokens).float()
        txt_feat = model.projection_head(txt_feat)
        txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)

    preds = np.zeros(len(dataset), dtype=int)

    with torch.no_grad():
        for imgs, idxs in tqdm(loader, desc=f"Testing {prompt_name}"):
            imgs = imgs.to(device)

            img_feat = model.clip_model.encode_image(imgs).float()
            img_feat = model.projection_head(img_feat)
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)

            logit_scale = model.clip_model.logit_scale.exp()
            logits = logit_scale * img_feat @ txt_feat.T

            preds[idxs] = torch.argmax(logits, dim=1).cpu().numpy()

    UAR, WAR, cm = compute_metrics(y_true, preds)

    print(f"UAR/WAR: {UAR:.2f}/{WAR:.2f}")

    # SAVE EVERYTHING
    save_dir = os.path.join(RESULT_ROOT, prompt_name.replace(" ", "_"))
    os.makedirs(save_dir, exist_ok=True)

    np.save(os.path.join(save_dir, "preds.npy"), preds)
    np.save(os.path.join(save_dir, "cm.npy"), cm)

    # save confusion matrix image
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, cmap="Blues", annot=True, fmt="d",
                xticklabels=RAF_MAP, yticklabels=RAF_MAP)
    plt.title(f"{prompt_name} | UAR={UAR:.2f}, WAR={WAR:.2f}")
    plt.savefig(os.path.join(save_dir, "confusion_matrix.png"))
    plt.close()


# ============================================================
# RUN ALL PROMPTS
# ============================================================
if __name__ == "__main__":
    print("\n=============== RUNNING ALL 5 PROMPT TESTS ON RAF ===============")

    for p in PROMPTS:
        test_prompt(p, PROMPTS[p])

    print("\nAll results saved inside:", RESULT_ROOT)
