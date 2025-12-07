# import argparse
# import os
# import torch
# import torch.nn as nn
# import torch.utils.data
# import torchvision.transforms as transforms
# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns
# from sklearn.metrics import confusion_matrix, classification_report
# from models.Exp_CLIP import ExpCLIP_Train
# from torch.utils.data import Dataset
# from PIL import Image
# from datetime import datetime

# # -------------------- Custom Dataset --------------------
# class CustomImageFolder(Dataset):
#     def __init__(self, root, transform=None):
#         self.samples = []
#         self.classes = sorted(os.listdir(root))
#         self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
#         self.transform = transform

#         for cls in self.classes:
#             cls_dir = os.path.join(root, cls)
#             if not os.path.isdir(cls_dir):
#                 continue
#             for fname in os.listdir(cls_dir):
#                 fpath = os.path.join(cls_dir, fname)
#                 if os.path.isfile(fpath) and fname.lower().endswith((".png", ".jpg", ".jpeg")):
#                     try:
#                         # test file readability once
#                         Image.open(fpath).verify()
#                         self.samples.append((fpath, self.class_to_idx[cls]))
#                     except Exception:
#                         print(f"⚠️ Unreadable at init, skipping: {fpath}")

#     def __len__(self):
#         return len(self.samples)

#     def __getitem__(self, idx):
#         path, label = self.samples[idx]
#         img = Image.open(path).convert("RGB")
#         if self.transform:
#             img = self.transform(img)
#         return img, label

# # -------------------- Arguments --------------------
# parser = argparse.ArgumentParser()
# parser.add_argument('--workers', type=int, default=0)  # safe on Windows
# parser.add_argument('--batch-size', type=int, default=16)
# parser.add_argument('--job-id', type=str, default="CAERS_run1")
# parser.add_argument('--load-model', type=str, default="CLIP_B32")
# args = parser.parse_args()

# # -------------------- Paths --------------------
# base_path = r"E:\LLM FYP\Exp-CLIP-main\datasets\CAER-S"
# test_data_file_path = os.path.join(base_path, "test")
# checkpoint_path = r"E:\LLM FYP\Exp-CLIP-main\myproject_checkpoint\CAERS_run1-model.pth"

# # -------------------- Main --------------------
# if __name__ == "__main__":
#     transform = transforms.Compose([
#         transforms.Resize((224, 224)),
#         transforms.ToTensor()
#     ])

#     test_dataset = CustomImageFolder(
#         root=test_data_file_path,
#         transform=transform
#     )

#     print("✅ Classes detected:", test_dataset.classes)
#     print("✅ Number of images:", len(test_dataset))

#     test_loader = torch.utils.data.DataLoader(
#         test_dataset,
#         batch_size=args.batch_size,
#         shuffle=False,
#         num_workers=args.workers,
#         pin_memory=True
#     )

#     # -------------------- Model --------------------
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     model = ExpCLIP_Train(args)
#     model = torch.nn.DataParallel(model).to(device)

#     state_dict = torch.load(checkpoint_path, map_location=device)
#     model.load_state_dict(state_dict, strict=False)
#     model.eval()
#     criterion = nn.CrossEntropyLoss()

#     # -------------------- Evaluation --------------------
#     all_preds, all_labels = [], []
#     test_loss, correct, total = 0.0, 0, 0

#     with torch.no_grad():
#         for images, targets in test_loader:
#             images, targets = images.to(device), targets.to(device)

#             _, logits, _ = model(images)
#             loss = criterion(logits, targets)

#             test_loss += loss.item() * images.size(0)
#             _, predicted = torch.max(logits, 1)
#             total += targets.size(0)
#             correct += predicted.eq(targets).sum().item()

#             all_preds.extend(predicted.cpu().numpy())
#             all_labels.extend(targets.cpu().numpy())

#     avg_loss = test_loss / total
#     accuracy = 100. * correct / total

#     print(f"\nTest Loss: {avg_loss:.4f}")
#     print(f"Test Accuracy: {accuracy:.2f}%")

#     # -------------------- Confusion Matrix --------------------
#     cm = confusion_matrix(all_labels, all_preds)
#     classes = test_dataset.classes

#     os.makedirs("./confusion_matrix", exist_ok=True)
#     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#     plt.figure(figsize=(10, 8))
#     sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
#                 xticklabels=classes, yticklabels=classes)
#     plt.xlabel("Predicted")
#     plt.ylabel("True")
#     plt.title("Confusion Matrix")
#     plt.savefig(f"./confusion_matrix/{args.job_id}_{timestamp}_confusion_matrix.png")
#     plt.close()

#     # -------------------- Classification Report --------------------
#     report = classification_report(all_labels, all_preds, target_names=classes)
#     print("\nClassification Report:\n", report)

#     os.makedirs("./myproject_log", exist_ok=True)
#     with open(f"./myproject_log/{args.job_id}_report.txt", "w") as f:
#         f.write(f"Test Loss: {avg_loss:.4f}\n")
#         f.write(f"Test Accuracy: {accuracy:.2f}%\n\n")
#         f.write(report)

# import argparse
# import os
# import glob
# import csv
# import torch
# import torch.nn as nn
# import torch.utils.data
# import torchvision.transforms as transforms
# import numpy as np
# import matplotlib.pyplot as plt
# from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, balanced_accuracy_score
# from models.Exp_CLIP import ExpCLIP_Train
# from torch.utils.data import Dataset, DataLoader
# from PIL import Image
# from datetime import datetime

# # -------------------- Try seaborn (optional) --------------------
# _HAS_SNS = True
# try:
#     import seaborn as sns
# except Exception:
#     _HAS_SNS = False

# # -------------------- Datasets --------------------
# IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")

# class LabeledImageFolder(Dataset):
#     """Expect: test/<ClassName>/*.jpg"""
#     def __init__(self, root, transform=None):
#         self.samples = []
#         self.transform = transform
#         # classes = subdirectories that contain at least one image
#         all_entries = [d for d in sorted(os.listdir(root)) if os.path.isdir(os.path.join(root, d))]
#         self.classes = []
#         for cls in all_entries:
#             cls_dir = os.path.join(root, cls)
#             has_img = any(fname.lower().endswith(IMG_EXTS) for fname in os.listdir(cls_dir))
#             if has_img:
#                 self.classes.append(cls)
#         self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

#         for cls in self.classes:
#             cls_dir = os.path.join(root, cls)
#             for fname in os.listdir(cls_dir):
#                 fpath = os.path.join(cls_dir, fname)
#                 if os.path.isfile(fpath) and fname.lower().endswith(IMG_EXTS):
#                     try:
#                         Image.open(fpath).verify()
#                         self.samples.append((fpath, self.class_to_idx[cls]))
#                     except Exception:
#                         print(f"⚠️ Unreadable at init, skipping: {fpath}")

#     def __len__(self):
#         return len(self.samples)

#     def __getitem__(self, idx):
#         path, label = self.samples[idx]
#         img = Image.open(path).convert("RGB")
#         if self.transform:
#             img = self.transform(img)
#         return img, label

# class UnlabeledImageDataset(Dataset):
#     """Expect: test/*.jpg (flat folder)"""
#     def __init__(self, root, transform=None):
#         self.transform = transform
#         self.paths = []
#         for ext in IMG_EXTS:
#             self.paths.extend(glob.glob(os.path.join(root, f"*{ext}")))
#         self.paths.sort()

#     def __len__(self):
#         return len(self.paths)

#     def __getitem__(self, idx):
#         p = self.paths[idx]
#         img = Image.open(p).convert("RGB")
#         if self.transform:
#             img = self.transform(img)
#         return img, p  # return path as ID

# # -------------------- Filename normalizer (for GT join) --------------------
# def _norm_name(name: str) -> str:
#     name = str(name).strip().lower().split('/')[-1].split('\\')[-1]
#     if name.endswith('.jpeg'): name = name[:-5] + '.jpg'
#     if name.endswith('_aligned.jpg'): name = name.replace('_aligned.jpg', '.jpg')
#     return name

# # -------------------- Simple checks --------------------
# def has_class_subfolders(root):
#     """True if there are subfolders containing image files."""
#     if not os.path.isdir(root):
#         return False
#     for entry in os.listdir(root):
#         sub = os.path.join(root, entry)
#         if os.path.isdir(sub):
#             if any(fn.lower().endswith(IMG_EXTS) for fn in os.listdir(sub)):
#                 return True
#     return False

# def count_images_in_root(root):
#     return sum(1 for fn in os.listdir(root) if fn.lower().endswith(IMG_EXTS))

# def plot_and_save_cm(cm, classes, out_path, title="Confusion Matrix"):
#     os.makedirs(os.path.dirname(out_path), exist_ok=True)
#     plt.figure(figsize=(10, 8))
#     if _HAS_SNS:
#         sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
#                     xticklabels=classes, yticklabels=classes)
#     else:
#         # Minimal matplotlib-only heatmap
#         plt.imshow(cm, interpolation='nearest')
#         plt.xticks(ticks=range(len(classes)), labels=classes, rotation=45, ha='right')
#         plt.yticks(ticks=range(len(classes)), labels=classes)
#         for i in range(cm.shape[0]):
#             for j in range(cm.shape[1]):
#                 plt.text(j, i, str(cm[i, j]), ha='center', va='center')
#         plt.colorbar()
#     plt.xlabel("Predicted")
#     plt.ylabel("True")
#     plt.title(title)
#     plt.tight_layout()
#     plt.savefig(out_path)
#     plt.close()

# # -------------------- Arguments --------------------
# parser = argparse.ArgumentParser()
# parser.add_argument('--workers', type=int, default=0)  # safe on Windows
# parser.add_argument('--batch-size', type=int, default=16)
# parser.add_argument('--batch-size-test-image', type=int, default=512)  # kept if your model expects it
# parser.add_argument('--job-id', type=str, default="CAERS_run1")
# parser.add_argument('--load-model', type=str, default="CLIP_B32")
# args = parser.parse_args()

# # -------------------- Paths --------------------
# base_path = r"E:\LLM FYP\Exp-CLIP-main\datasets\CAER-S"
# test_dir = os.path.join(base_path, "test")
# mapping_path = os.path.join(base_path, "list_patition_label.txt")  # CAER-S mapping (filename label_id in 1..7)
# checkpoint_path = r"E:\LLM FYP\Exp-CLIP-main\myproject_checkpoint\CAERS_run1-model.pth"

# # NEW: final results directory (everything saved here)
# FINAL_DIR = "./final_Results"
# os.makedirs(FINAL_DIR, exist_ok=True)

# # -------------------- Main --------------------
# if __name__ == "__main__":
#     print(f"📂 Test directory: {test_dir}")
#     transform = transforms.Compose([
#         transforms.Resize((224, 224)),
#         transforms.ToTensor()
#         # (Optional) add CLIP normalization if your training used it:
#         # transforms.Normalize([0.48145466,0.4578275,0.40821073],
#         #                      [0.26862954,0.26130258,0.27577711]),
#     ])

#     use_labeled = has_class_subfolders(test_dir)
#     flat_count = count_images_in_root(test_dir)

#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     model = ExpCLIP_Train(args)
#     model = torch.nn.DataParallel(model).to(device)

#     state_dict = torch.load(checkpoint_path, map_location=device)
#     model.load_state_dict(state_dict, strict=False)
#     model.eval()

#     # Your 7-class names/order (must match training head)
#     CLASS_NAMES = ['Anger','Disgust','Fear','Happy','Neutral','Sad','Surprise']

#     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

#     if use_labeled:
#         # -------------------- Labeled evaluation --------------------
#         test_dataset = LabeledImageFolder(test_dir, transform=transform)
#         print("✅ Mode: LABELED (class subfolders detected)")
#         print("✅ Classes detected:", test_dataset.classes)
#         print("✅ Number of images:", len(test_dataset))

#         if len(test_dataset) == 0:
#             raise SystemExit("⚠️ No images found in labeled structure.")

#         test_loader = DataLoader(
#             test_dataset,
#             batch_size=args.batch_size,
#             shuffle=False,
#             num_workers=args.workers,
#             pin_memory=True
#         )

#         criterion = nn.CrossEntropyLoss()
#         all_preds, all_labels = [], []
#         test_loss, correct, total = 0.0, 0, 0

#         with torch.no_grad():
#             for images, targets in test_loader:
#                 images, targets = images.to(device), targets.to(device)
#                 _, logits, _ = model(images)
#                 loss = criterion(logits, targets)

#                 test_loss += loss.item() * images.size(0)
#                 _, predicted = torch.max(logits, 1)
#                 total += targets.size(0)
#                 correct += predicted.eq(targets).sum().item()

#                 all_preds.extend(predicted.cpu().numpy())
#                 all_labels.extend(targets.cpu().numpy())

#         if total == 0:
#             raise SystemExit("⚠️ Dataloader yielded zero samples; check dataset.")

#         avg_loss = test_loss / total

#         # --- WAR/UAR ---
#         war = accuracy_score(all_labels, all_preds)              # standard accuracy
#         uar = balanced_accuracy_score(all_labels, all_preds)     # balanced accuracy

#         print(f"\nTest Loss: {avg_loss:.4f}")
#         print(f"WAR (accuracy): {war*100:.2f}%")
#         print(f"UAR (balanced accuracy): {uar*100:.2f}%")

#         # Confusion Matrix
#         cm = confusion_matrix(all_labels, all_preds)
#         cm_png_path = os.path.join(FINAL_DIR, f"{args.job_id}_{timestamp}_confusion_matrix.png")
#         plot_and_save_cm(cm, test_dataset.classes, cm_png_path, title="Confusion Matrix")
#         print(f"🖼️ Saved confusion matrix: {cm_png_path}")

#         # Classification Report
#         rep = classification_report(all_labels, all_preds, target_names=test_dataset.classes)

#         # Predictions CSV (optional, for consistency)
#         preds_csv = os.path.join(FINAL_DIR, f"{args.job_id}_{timestamp}_predictions.csv")
#         with open(preds_csv, "w", newline="", encoding="utf-8") as f:
#             w = csv.writer(f); w.writerow(["idx","pred_id","pred_label"])
#             for i, pid in enumerate(all_preds):
#                 w.writerow([i, pid, test_dataset.classes[pid]])

#         # --- FINAL one-file dump ---
#         final_txt = os.path.join(FINAL_DIR, f"{args.job_id}_{timestamp}_final_results.txt")
#         with open(final_txt, "w", encoding="utf-8") as f:
#             f.write(f"WAR (accuracy): {war*100:.2f}%\n")
#             f.write(f"UAR (balanced accuracy): {uar*100:.2f}%\n")
#             f.write(f"Confusion Matrix PNG: {cm_png_path}\n")
#             f.write(f"Predictions CSV: {preds_csv}\n\n")

#             f.write("Confusion Matrix (text):\n")
#             for row in cm:
#                 f.write(" ".join(str(x) for x in row) + "\n")
#             f.write("\nClassification Report:\n")
#             f.write(rep)
#         print(f"📝 Saved final results: {final_txt}")

#     elif flat_count > 0:
#         # -------------------- Unlabeled (flat) inference + WAR/UAR via mapping --------------------
#         print("✅ Mode: UNLABELED (flat folder detected)")
#         print("✅ Number of images:", flat_count)

#         test_dataset = UnlabeledImageDataset(test_dir, transform=transform)
#         test_loader = DataLoader(
#             test_dataset,
#             batch_size=args.batch_size,
#             shuffle=False,
#             num_workers=args.workers,
#             pin_memory=True
#         )

#         import torch.nn.functional as F
#         pred_rows = []  # filename, predicted_label, confidence

#         with torch.no_grad():
#             for images, paths in test_loader:
#                 images = images.to(device)
#                 _, logits, _ = model(images)   # returns (feat, logits, other)
#                 probs = F.softmax(logits, dim=1)
#                 confs, preds = probs.max(dim=1)

#                 for pth, pred, conf in zip(paths, preds.cpu().tolist(), confs.cpu().tolist()):
#                     label = CLASS_NAMES[pred] if 0 <= pred < len(CLASS_NAMES) else str(pred)
#                     pred_rows.append([os.path.basename(pth), label, round(float(conf), 4)])

#         # Save predictions (to final_Results)
#         preds_csv = os.path.join(FINAL_DIR, f"{args.job_id}_{timestamp}_predictions.csv")
#         with open(preds_csv, "w", newline="", encoding="utf-8") as f:
#             writer = csv.writer(f)
#             writer.writerow(["filename", "predicted_label", "confidence"])
#             writer.writerows(pred_rows)
#         print(f"📝 Saved predictions: {preds_csv}")

#         # --- Compute WAR/UAR if CAER-S mapping is available ---
#         if os.path.isfile(mapping_path):
#             import pandas as pd
#             # Load predictions
#             pred_df = pd.read_csv(preds_csv)
#             pred_df["filename_norm"] = pred_df["filename"].apply(_norm_name)

#             # Load GT and normalize; shift labels 1..7 -> 0..6
#             gt = pd.read_csv(mapping_path, sep=r"\s+", header=None, names=["filename","label_id"])
#             gt["filename_norm"] = gt["filename"].apply(_norm_name)
#             gt["label_id"] = gt["label_id"].astype(int) - 1  # IMPORTANT: 1..7 -> 0..6

#             # Map class names to ids
#             name2id = {n:i for i,n in enumerate(CLASS_NAMES)}
#             pred_df["pred_id"] = pred_df["predicted_label"].map(name2id)

#             # Join & filter
#             df = gt.merge(pred_df[["filename_norm","pred_id"]], on="filename_norm", how="inner")
#             df = df[(df["label_id"] >= 0) & (df["label_id"] < len(CLASS_NAMES))]

#             if len(df) == 0:
#                 print("ℹ️ Mapping found but no filenames matched for WAR/UAR (check names).")
#             else:
#                 y_true = df["label_id"].to_numpy()
#                 y_pred = df["pred_id"].to_numpy()

#                 war = accuracy_score(y_true, y_pred)
#                 uar = balanced_accuracy_score(y_true, y_pred)
#                 print(f"WAR (accuracy): {war*100:.2f}%")
#                 print(f"UAR (balanced accuracy): {uar*100:.2f}%")

#                 # Confusion matrix & report
#                 cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
#                 rep = classification_report(y_true, y_pred, target_names=CLASS_NAMES)

#                 # Save confusion matrix image in final_Results
#                 cm_png_path = os.path.join(FINAL_DIR, f"{args.job_id}_{timestamp}_confusion_matrix.png")
#                 plot_and_save_cm(cm, CLASS_NAMES, cm_png_path, title="Confusion Matrix")
#                 print(f"🖼️ Saved confusion matrix: {cm_png_path}")

#                 # --- FINAL one-file dump in final_Results ---
#                 final_txt = os.path.join(FINAL_DIR, f"{args.job_id}_{timestamp}_final_results.txt")
#                 with open(final_txt, "w", encoding="utf-8") as f:
#                     f.write(f"WAR (accuracy): {war*100:.2f}%\n")
#                     f.write(f"UAR (balanced accuracy): {uar*100:.2f}%\n")
#                     f.write(f"Confusion Matrix PNG: {cm_png_path}\n")
#                     f.write(f"Predictions CSV: {preds_csv}\n\n")

#                     f.write("Confusion Matrix (text):\n")
#                     for row in cm:
#                         f.write(" ".join(str(x) for x in row) + "\n")
#                     f.write("\nClassification Report:\n")
#                     f.write(rep)

#                 print(f"📝 Saved final results: {final_txt}")
#         else:
#             print("ℹ️ To compute WAR/UAR in flat mode, place 'list_patition_label.txt' in the CAER-S folder.")

#     else:
#         raise SystemExit("⚠️ No images found in test directory (neither labeled nor flat).")



import argparse, os, glob, csv
import torch, torch.nn as nn
import torch.utils.data
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, balanced_accuracy_score
from models.Exp_CLIP import ExpCLIP_Train
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from datetime import datetime

# optional seaborn
_HAS_SNS = True
try:
    import seaborn as sns
except Exception:
    _HAS_SNS = False

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")

# ---------------- Dataset ----------------
class UnlabeledImageDataset(Dataset):
    def __init__(self, root, transform=None):
        self.transform = transform
        self.paths = []
        for ext in IMG_EXTS:
            self.paths.extend(glob.glob(os.path.join(root, f"*{ext}")))
        self.paths.sort()
    def __len__(self): return len(self.paths)
    def __getitem__(self, idx):
        p = self.paths[idx]
        img = Image.open(p).convert("RGB")
        if self.transform: img = self.transform(img)
        return img, p

def _norm_name(name: str) -> str:
    name = str(name).strip().lower().split('/')[-1].split('\\')[-1]
    if name.endswith('.jpeg'): name = name[:-5] + '.jpg'
    if name.endswith('_aligned.jpg'): name = name.replace('_aligned.jpg', '.jpg')
    return name

def plot_and_save_cm(cm, classes, out_path, title="Confusion Matrix"):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.figure(figsize=(10, 8))
    if _HAS_SNS:
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=classes, yticklabels=classes)
    else:
        plt.imshow(cm, interpolation='nearest')
        plt.xticks(range(len(classes)), classes, rotation=45, ha='right')
        plt.yticks(range(len(classes)), classes)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j,i,str(cm[i,j]),ha='center',va='center')
        plt.colorbar()
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.title(title)
    plt.tight_layout(); plt.savefig(out_path); plt.close()

# ---------------- Arguments ----------------
parser = argparse.ArgumentParser()
parser.add_argument('--workers', type=int, default=0)
parser.add_argument('--batch-size', type=int, default=16)
parser.add_argument('--job-id', type=str, default="CAERS_run1")
parser.add_argument('--load-model', type=str, default="CLIP_B32")
args = parser.parse_args()

# ---------------- Paths ----------------
base_path = r"E:\LLM FYP\Exp-CLIP-main\datasets\CAER-S"
test_dir = os.path.join(base_path, "test")
mapping_path = os.path.join(base_path, "list_patition_label.txt")
checkpoint_path = r"E:\LLM FYP\Exp-CLIP-main\myproject_checkpoint\CAERS_run1-model.pth"
FINAL_DIR = "./final_Results"; os.makedirs(FINAL_DIR, exist_ok=True)

# ---------------- Label Orders ----------------
# Model head order (assumed)
MODEL_HEAD_ORDER = ['Anger','Disgust','Fear','Happy','Neutral','Sad','Surprise']
# Your requested label order
DESIRED_LABEL_ORDER = ['Surprise','Fear','Disgust','Happy','Sad','Anger','Neutral']
model_name2idx = {n:i for i,n in enumerate(MODEL_HEAD_ORDER)}
desired_name2idx = {n:i for i,n in enumerate(DESIRED_LABEL_ORDER)}
model_idx2desired_idx = np.array([desired_name2idx[name] for name in MODEL_HEAD_ORDER], dtype=int)

# ---------------- Main ----------------
if __name__ == "__main__":
    print(f"📂 Test directory: {test_dir}")
    transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
    ds = UnlabeledImageDataset(test_dir, transform=transform)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ExpCLIP_Train(args)
    model = torch.nn.DataParallel(model).to(device)
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict, strict=False); model.eval()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    import torch.nn.functional as F
    pred_rows, model_preds, basenames = [], [], []

    with torch.no_grad():
        for images, paths in loader:
            images = images.to(device)
            _, logits, _ = model(images)
            probs = F.softmax(logits, dim=1)
            confs, preds_model = probs.max(dim=1)
            model_preds.extend(preds_model.cpu().tolist())
            basenames.extend([os.path.basename(p) for p in paths])
            for pth, m_idx, conf in zip(paths, preds_model.cpu().tolist(), confs.cpu().tolist()):
                d_idx = int(model_idx2desired_idx[m_idx])
                pred_rows.append([os.path.basename(pth), DESIRED_LABEL_ORDER[d_idx], round(float(conf), 4)])

    preds_csv = os.path.join(FINAL_DIR, f"{args.job_id}_{timestamp}_predictions.csv")
    with open(preds_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f); writer.writerow(["filename","predicted_label","confidence"]); writer.writerows(pred_rows)
    print(f"📝 Saved predictions: {preds_csv}")

    # ---------------- Compute WAR/UAR ----------------
    if os.path.isfile(mapping_path):
        import pandas as pd
        pred_df = pd.read_csv(preds_csv)
        pred_df["filename_norm"] = pred_df["filename"].apply(_norm_name)
        pred_df["pred_id"] = pred_df["predicted_label"].map(lambda x: DESIRED_LABEL_ORDER.index(x))

        gt = pd.read_csv(mapping_path, sep=r"\s+", header=None, names=["filename","label_id"])
        gt["filename_norm"] = gt["filename"].apply(_norm_name)
        gt["label_id"] = gt["label_id"].astype(int) - 1  # shift 1–7 to 0–6 (desired order)

        df = gt.merge(pred_df[["filename_norm","pred_id"]], on="filename_norm", how="inner")
        df = df[(df["label_id"] >= 0) & (df["label_id"] < len(DESIRED_LABEL_ORDER))]

        if len(df) > 0:
            y_true, y_pred = df["label_id"].to_numpy(), df["pred_id"].to_numpy()
            war = accuracy_score(y_true, y_pred); uar = balanced_accuracy_score(y_true, y_pred)
            cm = confusion_matrix(y_true, y_pred, labels=list(range(len(DESIRED_LABEL_ORDER))))
            rep = classification_report(y_true, y_pred, target_names=DESIRED_LABEL_ORDER)

            cm_png_path = os.path.join(FINAL_DIR, f"{args.job_id}_{timestamp}_confusion_matrix.png")
            plot_and_save_cm(cm, DESIRED_LABEL_ORDER, cm_png_path)

            final_txt = os.path.join(FINAL_DIR, f"{args.job_id}_{timestamp}_final_results.txt")
            with open(final_txt, "w", encoding="utf-8") as f:
                f.write(f"WAR (accuracy): {war*100:.2f}%\n")
                f.write(f"UAR (balanced accuracy): {uar*100:.2f}%\n")
                f.write(f"Confusion Matrix PNG: {cm_png_path}\n")
                f.write(f"Predictions CSV: {preds_csv}\n\n")
                f.write("Confusion Matrix (text):\n")
                for row in cm: f.write(" ".join(str(x) for x in row) + "\n")
                f.write("\nClassification Report:\n"); f.write(rep)

            # -------- Print Zero-shot Style Block --------
            print("************************")
            print("************************************************************************** Zero-shot Prompt Type:  Class Name")
            print("******************** Static FER Zero-shot Performance ********************")
            print("************************* RAF_original")
            print(f"UAR/WAR: {uar*100:.2f}/{war*100:.2f}")
        else:
            print("⚠️ GT mapping found but no matches.")
    else:
        print("⚠️ No GT mapping file found, skipping WAR/UAR.")
