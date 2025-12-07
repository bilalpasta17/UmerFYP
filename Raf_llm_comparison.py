# import os
# import torch
# import numpy as np
# import pandas as pd
# import torch.nn.functional as F
# from PIL import Image
# from tqdm import tqdm
# import matplotlib.pyplot as plt
# import seaborn as sns
# from sklearn.metrics import confusion_matrix

# from torchvision import transforms
# from transformers import T5Tokenizer, T5EncoderModel

# # ==================== CONFIG ====================
# device = "cuda" if torch.cuda.is_available() else "cpu"

# img_root = r"E:\LLM FYP\Exp-CLIP-main\datasets\CAER-S\test"
# label_file = r"E:\LLM FYP\Exp-CLIP-main\datasets\CAER-S\list_patition_label.txt"
# save_dir = r"E:\LLM FYP\Exp-CLIP-main\final_RAF_Format\llm_t5base_full"
# checkpoint_path = r"E:\LLM FYP\Exp-CLIP-main\myproject_checkpoint\CAERS_run1-epoch4.pth"

# os.makedirs(save_dir, exist_ok=True)

# CLASSES = ['Anger', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# # ==================== LOAD CLIP MODEL ====================
# from models.clip import clip
# clip_model, preprocess = clip.load("ViT-B/32", device=device, jit=False)
# clip_model.eval()

# # Projection head (512 -> 768)
# projection = torch.nn.Linear(512, 768).to(device)

# if os.path.exists(checkpoint_path):
#     checkpoint = torch.load(checkpoint_path, map_location=device)
#     print(f"✅ Loaded checkpoint: {checkpoint_path}")
# else:
#     print("⚠️ Checkpoint not found — using random projection layer.")

# # ==================== LOAD LLM (T5-base) ====================
# tokenizer = T5Tokenizer.from_pretrained("t5-base")
# t5 = T5EncoderModel.from_pretrained("t5-base").to(device).eval()

# # Encode emotion text prompts
# with torch.no_grad():
#     text_inputs = tokenizer(
#         [f"A photo of a face showing {emo} emotion" for emo in CLASSES],
#         padding=True, return_tensors="pt"
#     ).to(device)
#     text_features = t5(**text_inputs).last_hidden_state.mean(dim=1)
#     text_features = F.normalize(text_features, dim=-1)

# # ==================== LOAD LABEL FILE ====================
# lines = open(label_file, "r").read().strip().splitlines()

# image_paths, labels = [], []
# for line in lines:
#     parts = line.split()
#     if len(parts) < 2:
#         continue
#     filename, label = parts[0], int(parts[1]) - 1  # 0-index labels

#     # ✅ Auto-fix for "_aligned" issue
#     if "_aligned" not in filename:
#         filename = filename.replace(".jpg", "_aligned.jpg")

#     img_path = os.path.join(img_root, filename)
#     if os.path.exists(img_path):
#         image_paths.append(img_path)
#         labels.append(label)
#     else:
#         print(f"⚠️ Skipped missing file: {filename}")

# print(f"📸 Found {len(image_paths)} valid images for testing.")

# # ==================== IMAGE TRANSFORM ====================
# transform = preprocess

# # ==================== EVALUATION ====================
# clip_model.eval()
# preds, logits_all = [], []

# for img_path in tqdm(image_paths, desc="Evaluating RAF with LLM-T5"):
#     try:
#         image = transform(Image.open(img_path).convert("RGB")).unsqueeze(0).to(device)
#     except Exception as e:
#         print(f"❌ Skipped {os.path.basename(img_path)}: {e}")
#         continue

#     with torch.no_grad():
#         img_feat = clip_model.encode_image(image).float()
#         img_feat = F.normalize(img_feat, dim=-1)
#         img_feat = projection(img_feat)
#         img_feat = F.normalize(img_feat, dim=-1)
#         sims = torch.matmul(img_feat, text_features.T).squeeze(0)
#         pred = sims.argmax().item()
#         preds.append(pred)
#         logits_all.append(sims.cpu().numpy())

# # ==================== SAVE RAW OUTPUT ====================
# df = pd.DataFrame({
#     "image": [os.path.basename(p) for p in image_paths],
#     "true_label": [CLASSES[l] for l in labels],
#     "predicted_label": [CLASSES[p] for p in preds]
# })
# df.to_csv(os.path.join(save_dir, "raf_predictions.csv"), index=False)
# np.save(os.path.join(save_dir, "logits.npy"), np.array(logits_all))

# # ==================== METRICS ====================
# labels_np = np.array(labels)
# preds_np = np.array(preds)
# cm = confusion_matrix(labels_np, preds_np, labels=np.arange(len(CLASSES)))

# # --- Stylish Confusion Matrix (like AffectNet version) ---
# plt.figure(figsize=(8, 7))
# sns.heatmap(
#     cm,
#     annot=True,
#     fmt="d",
#     cmap="Blues",
#     xticklabels=CLASSES,
#     yticklabels=CLASSES
# )
# plt.title("Confusion Matrix", fontsize=16)
# plt.xlabel("Predicted label", fontsize=12)
# plt.ylabel("True label", fontsize=12)
# plt.xticks(rotation=45, ha='right')
# plt.yticks(rotation=0)
# plt.tight_layout()
# plt.savefig(os.path.join(save_dir, "confusion_matrix.png"), dpi=220)
# plt.close()

# # WAR / UAR
# war = (labels_np == preds_np).mean() * 100
# uar_list = []
# for c in range(len(CLASSES)):
#     idx = np.where(labels_np == c)[0]
#     if len(idx) > 0:
#         uar_list.append(((preds_np[idx] == c).sum() / len(idx)) * 100)
# uar = np.mean(uar_list)

# with open(os.path.join(save_dir, "summary_metrics.txt"), "w") as f:
#     f.write(f"WAR: {war:.2f}%\nUAR: {uar:.2f}%\n")

# print(f"\n✅ Evaluation Complete!")
# print(f"📊 WAR: {war:.2f}% | UAR: {uar:.2f}%")
# print(f"💾 Results saved to: {save_dir}")




import os
import torch
import numpy as np
import pandas as pd
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, balanced_accuracy_score

from torchvision import transforms
from transformers import T5Tokenizer, T5EncoderModel

# ==================== CONFIG ====================
device = "cuda" if torch.cuda.is_available() else "cpu"

img_root = r"E:\LLM FYP\Exp-CLIP-main\datasets\CAER-S\test"
label_file = r"E:\LLM FYP\Exp-CLIP-main\datasets\CAER-S\list_patition_label.txt"
save_dir = r"E:\LLM FYP\Exp-CLIP-main\final_RAF_Format\llm_t5base_eval"
checkpoint_path = r"E:\LLM FYP\Exp-CLIP-main\myproject_checkpoint\CAERS_run1-epoch4.pth"

os.makedirs(save_dir, exist_ok=True)

CLASSES = ['Anger', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
C = len(CLASSES)

# ==================== LOAD CLIP MODEL ====================
from models.clip import clip
clip_model, preprocess = clip.load("ViT-B/32", device=device, jit=False)
clip_model.eval()

projection = torch.nn.Linear(512, 768).to(device)
if os.path.exists(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    print(f"✅ Loaded checkpoint: {checkpoint_path}")
else:
    print("⚠️ Checkpoint not found — using random projection layer.")

# ==================== LOAD LLM (T5-base) ====================
tokenizer = T5Tokenizer.from_pretrained("t5-base")
t5 = T5EncoderModel.from_pretrained("t5-base").to(device).eval()

# Encode emotion text prompts (LLM version)
with torch.no_grad():
    text_inputs = tokenizer(
        [f"A photo of a face showing {emo} emotion" for emo in CLASSES],
        padding=True, return_tensors="pt"
    ).to(device)
    text_features_llm = t5(**text_inputs).last_hidden_state.mean(dim=1)
    text_features_llm = F.normalize(text_features_llm, dim=-1)

# Create baseline dummy text embeddings (CLIP-only test)
text_features_clip = torch.eye(C, 768).to(device)
text_features_clip = F.normalize(text_features_clip, dim=-1)

# ==================== LOAD LABEL FILE ====================
lines = open(label_file, "r").read().strip().splitlines()

image_paths, labels = [], []
for line in lines:
    parts = line.split()
    if len(parts) < 2: continue
    filename, label = parts[0], int(parts[1]) - 1
    if "_aligned" not in filename:
        filename = filename.replace(".jpg", "_aligned.jpg")
    img_path = os.path.join(img_root, filename)
    if os.path.exists(img_path):
        image_paths.append(img_path)
        labels.append(label)
print(f"📸 Found {len(image_paths)} valid test images.")

transform = preprocess

# ==================== FUNCTION TO EVALUATE MODEL ====================
def evaluate(text_features, label_name):
    preds, logits_all = [], []
    for img_path in tqdm(image_paths, desc=f"Evaluating {label_name}"):
        try:
            image = transform(Image.open(img_path).convert("RGB")).unsqueeze(0).to(device)
        except Exception:
            continue
        with torch.no_grad():
            img_feat = clip_model.encode_image(image).float()
            img_feat = F.normalize(img_feat, dim=-1)
            img_feat = projection(img_feat)
            img_feat = F.normalize(img_feat, dim=-1)
            sims = torch.matmul(img_feat, text_features.T).squeeze(0)
            pred = sims.argmax().item()
            preds.append(pred)
            logits_all.append(sims.cpu().numpy())
    preds = np.array(preds)
    logits_all = np.array(logits_all)
    labels_np = np.array(labels)
    cm = confusion_matrix(labels_np, preds, labels=np.arange(C))
    war = (labels_np == preds).mean() * 100
    uar = balanced_accuracy_score(labels_np, preds) * 100
    return preds, cm, war, uar, logits_all

# ==================== RUN BOTH MODELS ====================
preds_llm, cm_llm, war_llm, uar_llm, _ = evaluate(text_features_llm, "CLIP + LLM (T5)")
preds_clip, cm_clip, war_clip, uar_clip, _ = evaluate(text_features_clip, "CLIP-only baseline")

# ==================== SAVE RESULTS ====================
def plot_confusion(cm, name):
    plt.figure(figsize=(8,7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"confusion_matrix_{name.replace(' ', '_')}.png"), dpi=220)
    plt.close()

plot_confusion(cm_clip, "CLIP-only")
plot_confusion(cm_llm, "CLIP+LLM")

# Save text report
with open(os.path.join(save_dir, "llm_effectiveness_results.txt"), "w") as f:
    f.write("==== CLIP-only baseline ====\n")
    f.write(f"WAR: {war_clip:.2f}%\nUAR: {uar_clip:.2f}%\n\n")
    f.write("==== CLIP + LLM (T5) ====\n")
    f.write(f"WAR: {war_llm:.2f}%\nUAR: {uar_llm:.2f}%\n\n")
    f.write(f"LLM Improvement: ΔWAR = {war_llm - war_clip:.2f}% | ΔUAR = {uar_llm - uar_clip:.2f}%\n")

# ==================== PRINT SUMMARY ====================
print("\n✅ Evaluation Complete!")
print(f"📊 CLIP-only:  WAR={war_clip:.2f}% | UAR={uar_clip:.2f}%")
print(f"📊 CLIP+LLM:   WAR={war_llm:.2f}% | UAR={uar_llm:.2f}%")
print(f"🚀 LLM Gain:    +{war_llm - war_clip:.2f}% WAR | +{uar_llm - uar_clip:.2f}% UAR")
print(f"💾 Results saved to: {save_dir}")
