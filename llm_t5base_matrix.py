import os, re, numpy as np, torch, torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, balanced_accuracy_score

# ===== Config =====
device   = "cuda" if torch.cuda.is_available() else "cpu"
IMG_DIR  = r"E:\LLM FYP\Exp-CLIP-main\datasets\CAER-S\test_Affecnet"
GT_CSV   = r"E:\LLM FYP\Exp-CLIP-main\datasets\CAER-S\affectnet_labels_clean.csv"  # filename,label_id in 0..6
SAVE_DIR = r"E:\LLM FYP\Exp-CLIP-main\final_Affectnet_Format\llm_t5base_matrix"
os.makedirs(SAVE_DIR, exist_ok=True)

# Your strict 7-class order everywhere
CLASSES = ['Surprise','Fear','Disgust','Happy','Sad','Anger','Neutral']
C = len(CLASSES)

def norm_name(p: str) -> str:
    b = str(p).strip().replace("\\", "/").split("/")[-1].lower()
    if b.endswith(".jpeg"): b = b[:-5] + ".jpg"
    if b.endswith("_aligned.jpg"): b = b.replace("_aligned.jpg", ".jpg")
    return b

def load_gt(csv_path: str):
    df = pd.read_csv(csv_path)
    col_lab = "label_id" if "label_id" in df.columns else "label"
    if col_lab not in df.columns:
        raise ValueError("CSV must contain 'label_id' or 'label' column.")
    df["label_id"] = df[col_lab].astype(int)
    df["filename_norm"] = df["filename"].apply(norm_name)
    df = df[(df["label_id"] >= 0) & (df["label_id"] < C)].copy()
    return df[["filename_norm","label_id"]]

def plot_confusion(cm, classes, out_png, title="Confusion Matrix"):
    try:
        import seaborn as sns
        plt.figure(figsize=(7, 6))
        ax = sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                         xticklabels=classes, yticklabels=classes)
        ax.set_xlabel("Predicted label"); ax.set_ylabel("True label"); ax.set_title(title)
        plt.xticks(rotation=45, ha='right'); plt.yticks(rotation=0)
        plt.tight_layout(); plt.savefig(out_png, dpi=220); plt.close()
    except Exception:
        plt.figure(figsize=(7,6))
        plt.imshow(cm, cmap="Blues")
        plt.xticks(range(len(classes)), classes, rotation=45, ha='right')
        plt.yticks(range(len(classes)), classes)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=8)
        plt.xlabel("Predicted label"); plt.ylabel("True label"); plt.title(title)
        plt.tight_layout(); plt.savefig(out_png, dpi=220); plt.close()

# ===== Load towers =====
from models.clip import clip
from transformers import T5Tokenizer, T5EncoderModel

clip_model, preprocess = clip.load("ViT-B/32", device=device, jit=False)
clip_model.eval()

tokenizer = T5Tokenizer.from_pretrained("t5-base")
llm = T5EncoderModel.from_pretrained("t5-base").to(device).eval()

# 512 (CLIP img) -> 768 (T5 text)
projector = torch.nn.Linear(512, 768).to(device).eval()

# ===== Encode prompts (text) =====
with torch.no_grad():
    prompts = [f"A photo of a face showing {c} expression" for c in CLASSES]
    tok = tokenizer(prompts, padding=True, return_tensors="pt").to(device)
    text_feats = llm(**tok).last_hidden_state.mean(dim=1)      # [7,768]
    text_feats = F.normalize(text_feats, dim=-1)                # row-norm

# ===== Encode images (CLIP) and predict labels =====
files = [f for f in os.listdir(IMG_DIR) if re.search(r"\.(png|jpe?g|bmp|webp)$", f, re.I)]
files.sort(key=lambda x: x.lower())

names_norm, preds = [], []
for fn in tqdm(files, desc="Predicting"):
    path = os.path.join(IMG_DIR, fn)
    try:
        img = Image.open(path).convert("RGB")
    except Exception:
        continue
    with torch.no_grad():
        image = preprocess(img).unsqueeze(0).to(device)
        img_feat = clip_model.encode_image(image).float()       # [1,512]
        img_feat = F.normalize(img_feat, dim=-1)
        img_feat = projector(img_feat)                          # [1,768]
        img_feat = F.normalize(img_feat, dim=-1)
        sims = (img_feat @ text_feats.T)                        # [1,7]
        pred = int(sims.argmax(dim=1).item())

    names_norm.append(norm_name(fn))
    preds.append(pred)

pred_df = pd.DataFrame({"filename_norm": names_norm, "pred_id": preds})

# ===== Join with GT & build confusion matrix =====
gt_df = load_gt(GT_CSV)
df = gt_df.merge(pred_df, on="filename_norm", how="inner")

if df.empty:
    raise SystemExit("No filename matches between GT and images. Check names/paths.")

y_true = df["label_id"].to_numpy()
y_pred = df["pred_id"].to_numpy()

cm = confusion_matrix(y_true, y_pred, labels=list(range(C)))
war = accuracy_score(y_true, y_pred) * 100.0
uar = balanced_accuracy_score(y_true, y_pred) * 100.0
rep = classification_report(y_true, y_pred, target_names=CLASSES, zero_division=0)

# ===== Save outputs =====
cm_png = os.path.join(SAVE_DIR, "confusion_matrix.png")
plot_confusion(cm, CLASSES, cm_png, title="Confusion Matrix")

np.savetxt(os.path.join(SAVE_DIR, "confusion_matrix.csv"), cm, fmt="%d", delimiter=",")
with open(os.path.join(SAVE_DIR, "results.txt"), "w", encoding="utf-8") as f:
    f.write(f"WAR (accuracy): {war:.2f}%\n")
    f.write(f"UAR (balanced accuracy): {uar:.2f}%\n\n")
    f.write("Confusion Matrix (rows=true, cols=pred):\n")
    for row in cm: f.write(" ".join(str(int(x)) for x in row) + "\n")
    f.write("\nClassification Report:\n" + rep)

print("✅ Saved:")
print(" -", cm_png)
print(" -", os.path.join(SAVE_DIR, "confusion_matrix.csv"))
print(" -", os.path.join(SAVE_DIR, "results.txt"))
print(f"WAR={war:.2f}%  UAR={uar:.2f}%  (classes: {CLASSES})")
