# # import torch
# # import torchvision.transforms as transforms
# # from PIL import Image
# # from models.Exp_CLIP import ExpCLIP_Test

# # # Emotion prompts (same order as training)
# # EMOTIONS = [
# #     "A photo of a face showing anger emotion",
# #     "A photo of a face showing disgust emotion",
# #     "A photo of a face showing fear emotion",
# #     "A photo of a face showing happy emotion",
# #     "A photo of a face showing sad emotion",
# #     "A photo of a face showing surprise emotion",
# #     "A photo of a face showing neutral emotion"
# # ]

# # # Image preprocessing
# # transform = transforms.Compose([
# #     transforms.Resize((224, 224)),
# #     transforms.ToTensor()
# # ])

# # # ===========================
# # # Load Image Function
# # # ===========================
# # def load_image(path):
# #     img = Image.open(path).convert("RGB")
# #     return transform(img).unsqueeze(0)


# # # ===========================
# # # MAIN
# # # ===========================
# # def main():

# #     # -------------------------------
# #     # Path to a single test image
# #     # -------------------------------
# #     image_path = r"E:\LLM FYP\Exp-CLIP-main\datasets\CAER-S\test_Affecnet\25.jpg"

# #     # -------------------------------
# #     # Load model
# #     # -------------------------------
# #     device = "cuda" if torch.cuda.is_available() else "cpu"

# #     class Args: pass
# #     args = Args()
# #     args.load_model = "CLIP_B32"   # same as training

# #     model = ExpCLIP_Test(args).to(device)

# #     # Load trained projection head
# #     checkpoint = r"./checkpoint/CAERS_run1.pth"
# #     state = torch.load(checkpoint, map_location=device)
# #     model.projection_head.load_state_dict(state)

# #     model.eval()

# #     # -------------------------------
# #     # Load Image
# #     # -------------------------------
# #     image = load_image(image_path).to(device)

# #     # -------------------------------
# #     # Predict
# #     # -------------------------------
# #     with torch.no_grad():
# #         logits = model(image, EMOTIONS)
# #         probs = logits.softmax(dim=-1)

# #         pred_idx = probs.argmax().item()
# #         pred_label = EMOTIONS[pred_idx]
# #         confidence = probs[0, pred_idx].item() * 100

# #     print("====================================")
# #     print(f"Image: {image_path}")
# #     print(f"Prediction: {pred_label}")
# #     print(f"Confidence: {confidence:.2f}%")
# #     print("====================================")


# # if __name__ == "__main__":
# #     main()

# import torch
# import torch.nn.parallel
# import torch.optim
# import torch.utils.data
# import torch.utils.data.distributed
# import matplotlib
# matplotlib.use('Agg')
# import numpy as np
# from data_loader.video_dataloader import test_data_loader
# from sklearn.metrics import confusion_matrix
# import warnings
# warnings.filterwarnings("ignore", category=UserWarning)
# from models.Text import *
# from models.Exp_CLIP import ExpCLIP_Test
# import argparse
# import torchvision.transforms as transforms
# import torchvision.datasets as datasets
# import matplotlib.pyplot as plt
# import itertools

# # ----------------- args & checkpoint path -----------------
# parser = argparse.ArgumentParser()
# parser.add_argument('--load-model', type=str)
# parser.add_argument('--job-id', type=str)
# args = parser.parse_args()

# pretrain_model_path = './checkpoint/' + args.job_id + "-model.pth"

# print('************************')
# for k, v in vars(args).items():
#     print(k, '=', v)
# print('************************')

# # ----------------- build model & load projection head -----------------
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# model = ExpCLIP_Test(args).to(device)
# state_dict = model.state_dict()

# # load checkpoint to device
# pre_train_model = torch.load(pretrain_model_path, map_location=device)

# # handle different key formats (mlp.weight, module.mlp.weight, etc.)
# loaded = False
# for name, param in pre_train_model.items():
#     if "mlp.weight" in name:
#         # our model key (no DataParallel)
#         state_dict["projection_head.mlp.weight"].copy_(param)
#         loaded = True
#         print(f"Loaded projection head from checkpoint key: {name}")

# if not loaded:
#     print("WARNING: did not find any key containing 'mlp.weight' in checkpoint!")

# model.eval()


# # ----------------- zero-shot test function -----------------
# def zero_shot_test(set=0, dataset_=None, mode_task=None, FER_prompt_=None, prompt_type=None):

#     DATASET_PATH_MAPPING = {
#         "RAFDB": "/data/EECS-IoannisLab/datasets/Static_FER_Datasets/RAFDB_Face/test/",
#         "AffectNet7": "/data/EECS-IoannisLab/datasets/Static_FER_Datasets/AffectNet7_Face/test/",
#         "AffectNet8": "/data/EECS-IoannisLab/datasets/Static_FER_Datasets/AffectNet8_Face/test/",
#         "FERPlus": "/data/EECS-IoannisLab/datasets/Static_FER_Datasets/FERPlus_Face/test/",
#         "DFEW": "./annotation/DFEW_set_" + str(set + 1) + "_test.txt",
#         "FERV39k": "./annotation/FERV39k_test.txt",
#         "MAFW": "./annotation/MAFW_set_" + str(set + 1) + "_test.txt",
#         "AFEW": "./annotation/AFEW_validation.txt",

#         # >>> YOUR DATASET <<<
#         "CAERS": r"E:\LLM FYP\Exp-CLIP-main\datasets\CAER-S\test",
#     }

#     test_data_path = DATASET_PATH_MAPPING[dataset_]
#     zero_shot_prompt = FER_prompt_[dataset_]

#     # number of classes for each dataset
#     if dataset_ in ["RAFDB", "AffectNet7", "DFEW", "FERV39k", "AFEW", "CAERS"]:
#         prompt_number = int(len(zero_shot_prompt) / 7)
#     elif dataset_ in ["AffectNet8", "FERPlus"]:
#         prompt_number = int(len(zero_shot_prompt) / 8)
#     elif dataset_ in ["MAFW"]:
#         prompt_number = int(len(zero_shot_prompt) / 11)

#     if mode_task == "Static_FER":
#         batch_size_ = 16   # smaller to avoid CUDA OOM
#         test_data = datasets.ImageFolder(
#             test_data_path,
#             transforms.Compose([
#                 transforms.Resize((224, 224)),
#                 transforms.ToTensor()
#             ])
#         )
#         confusion_matrix_path = "./confusion_matrix/" + args.load_model + "-" + dataset_ + '-' + prompt_type + '.pdf'
#     elif mode_task == "Dynamic_FER":
#         batch_size_ = 64
#         test_data = test_data_loader(
#             list_file=test_data_path,
#             num_segments=16,
#             duration=1,
#             image_size=224
#         )
#         confusion_matrix_path = "./confusion_matrix/" + args.load_model + "-" + dataset_ + '-' + str(set) + '-' + prompt_type + '.pdf'

#     test_loader = torch.utils.data.DataLoader(
#         test_data,
#         batch_size=batch_size_,
#         shuffle=False,
#         num_workers=2,
#         pin_memory=True
#     )

#     correct = 0
#     with torch.no_grad():
#         for i, (images, target) in enumerate(test_loader):

#             images = images.to(device)
#             target = target.to(device)

#             if mode_task == "Static_FER":
#                 n, _, _, _ = images.shape
#                 logit_scale, image_features, text_features = model(
#                     image=images,
#                     text=zero_shot_prompt,
#                     mode_task="Static_FER"
#                 )
#             elif mode_task == "Dynamic_FER":
#                 n, _, _, _, _ = images.shape
#                 logit_scale, image_features, text_features = model(
#                     image=images,
#                     text=zero_shot_prompt,
#                     mode_task="Dynamic_FER"
#                 )

#             # logits per class (after averaging prompts of same class)
#             output = logit_scale * image_features @ text_features.t()
#             output = output.view(n, -1, prompt_number)
#             output = torch.mean(output, dim=-1)

#             predicted = output.argmax(dim=1, keepdim=True)
#             correct += predicted.eq(target.view_as(predicted)).sum().item()

#             # === OPTIONAL: print LLM descriptions for first batch of CAERS ===
#             if i == 0 and dataset_ == "CAERS":
#                 logits_prompt = logit_scale * image_features @ text_features.t()  # [n, num_prompts]
#                 probs_prompt = logits_prompt.softmax(dim=-1)
#                 top_vals, top_idx = probs_prompt.topk(3, dim=-1)

#                 for b in range(min(5, n)):  # show first 5 images
#                     cls_id = predicted[b].item()
#                     cls_name = Emotion_name_dic[dataset_][cls_id]
#                     print(f"\nImage {b} (predicted: {cls_name})")
#                     for k in range(3):
#                         idx = top_idx[b, k].item()
#                         score = top_vals[b, k].item()
#                         sentence = zero_shot_prompt[idx]
#                         print(f"  #{k + 1} ({score:.3f}) -> {sentence}")

#             if i == 0:
#                 all_predicted = predicted
#                 all_targets = target
#             else:
#                 all_predicted = torch.cat((all_predicted, predicted), 0)
#                 all_targets = torch.cat((all_targets, target), 0)

#     war = 100. * correct / len(test_loader.dataset)

#     # Compute confusion matrix
#     _confusion_matrix = confusion_matrix(
#         all_targets.data.cpu().numpy(),
#         all_predicted.cpu().numpy()
#     )
#     np.set_printoptions(precision=4)
#     normalized_cm = _confusion_matrix.astype('float') / _confusion_matrix.sum(axis=1)[:, np.newaxis]
#     normalized_cm = normalized_cm * 100
#     list_diag = np.diag(normalized_cm)
#     uar = list_diag.mean()

#     # Plot normalized confusion matrix
#     plt.figure(figsize=(10, 8))
#     plt.imshow(normalized_cm, interpolation='nearest', cmap=plt.cm.Reds)
#     plt.colorbar()
#     tick_marks = np.arange(len(Emotion_name_dic[dataset_]))
#     plt.xticks(tick_marks, Emotion_name_dic[dataset_], rotation=45)
#     plt.yticks(tick_marks, Emotion_name_dic[dataset_])

#     fmt = '.2f'
#     thresh = normalized_cm.max() / 2.
#     for i, j in itertools.product(range(normalized_cm.shape[0]), range(normalized_cm.shape[1])):
#         plt.text(j, i, format(normalized_cm[i, j], fmt), fontsize=12,
#                  horizontalalignment="center",
#                  color="white" if normalized_cm[i, j] > thresh else "black")

#     plt.ylabel('True label', fontsize=18)
#     plt.xlabel('Predicted label', fontsize=18)
#     plt.tight_layout()
#     plt.savefig(confusion_matrix_path)
#     plt.close()

#     return uar, war


# # ----------------- wrapper for FER test -----------------
# def zero_shot_test_FER(FER_prompt_, type_):

#     # Only your dataset
#     datasets_ = ["CAERS"]

#     print('******************** Static FER Zero-shot Performance ********************')
#     for dataset in datasets_:
#         uar, war = zero_shot_test(
#             dataset_=dataset,
#             mode_task="Static_FER",
#             FER_prompt_=FER_prompt_,
#             prompt_type=type_
#         )
#         print(f'************************* {dataset}')
#         print(f"UAR/WAR: {uar:.2f}/{war:.2f}")


# class RecorderMeter(object):
#     pass


# # ----------------- main -----------------
# if __name__ == "__main__":

#     for i, FER_prompt in enumerate(FER_prompt_list):
#         print('************************************************************************** Zero-shot Prompt Type: ', FER_prompt_type_list[i])
#         type_ = "type" + str(i + 1)
#         zero_shot_test_FER(FER_prompt, type_)

#heaviest
# import os
# import torch
# import numpy as np
# import pandas as pd
# from PIL import Image
# import seaborn as sns
# import matplotlib.pyplot as plt
# from sklearn.metrics import confusion_matrix
# from torch.utils.data import Dataset, DataLoader
# import torchvision.transforms as transforms

# from models.Exp_CLIP import ExpCLIP_Test

# # =========================================================
# # PATHS (YOUR FOLDER)
# # =========================================================
# BASE_DIR = r"E:\LLM FYP\Exp-CLIP-main\datasets\AffectNet"
# IMG_ROOT = os.path.join(BASE_DIR, "images")
# LABEL_CSV = os.path.join(BASE_DIR, "expression_values_sorted (1).csv")
# SAVE_DIR = BASE_DIR
# CHECKPOINT_PATH = r"E:\LLM FYP\Exp-CLIP-main\myproject_checkpoint\CAERS_run1-epoch4.pth"

# # =========================================================
# # AUTOMATIC 5 PROMPTS
# # =========================================================
# PROMPTS = {
#     "Class Name": [
#         "Neutral", "Happy", "Sad", "Surprise",
#         "Fear", "Disgust", "Anger", "Contempt"
#     ],

#     "An Expression of Name": [
#         "an expression of a neutral face",
#         "an expression of a happy face",
#         "an expression of a sad face",
#         "an expression of a surprised face",
#         "an expression of a fearful face",
#         "an expression of a disgusted face",
#         "an expression of an angry face",
#         "an expression of a contemptuous face"
#     ],

#     "A Photo of A Face with An Expression of Name": [
#         "a photo of a face with a neutral expression",
#         "a photo of a face with a happy expression",
#         "a photo of a face with a sad expression",
#         "a photo of a face with a surprised expression",
#         "a photo of a face with a fearful expression",
#         "a photo of a face with a disgusted expression",
#         "a photo of a face with an angry expression",
#         "a photo of a face with a contempt expression"
#     ],

#     "Expression Ensemble Five": [
#         "a face showing neutral emotion, calm, blank",
#         "a face showing happiness, smiling",
#         "a face showing sadness, downcast eyes",
#         "a face showing surprise, wide eyes",
#         "a face showing fear, tense face",
#         "a face showing disgust, scrunched nose",
#         "a face showing anger, tense jaw",
#         "a face showing contempt, corner lip raised"
#     ],

#     "Expression Ensemble Ten": [
#         "a person showing a neutral expression",
#         "a person smiling happily",
#         "a person looking sad",
#         "a person showing surprise",
#         "a person showing fear",
#         "a person showing disgust",
#         "a person showing anger",
#         "a person showing contempt"
#     ]
# }

# EMOTIONS = [
#     "Neutral", "Happy", "Sad", "Surprise",
#     "Fear", "Disgust", "Anger", "Contempt"
# ]

# # =========================================================
# # CORRUPTION-SAFE DATASET
# # =========================================================
# class AffectNetImages(Dataset):
#     def __init__(self, root, transform=None):
#         self.transform = transform

#         valid_ext = (".jpg", ".jpeg", ".png", ".bmp")
#         self.paths = [
#             os.path.join(root, f)
#             for f in os.listdir(root)
#             if f.lower().endswith(valid_ext)
#         ]
#         self.paths.sort()

#     def __len__(self):
#         return len(self.paths)

#     def safe_load(self, path):
#         try:
#             return Image.open(path).convert("RGB")
#         except:
#             print(f"[WARNING] Skipping corrupted image: {path}")
#             return Image.new("RGB", (224, 224), (0, 0, 0))

#     def __getitem__(self, idx):
#         img = self.safe_load(self.paths[idx])
#         if self.transform:
#             img = self.transform(img)
#         return img, idx


# # =========================================================
# # TRANSFORMS
# # =========================================================
# transform = transforms.Compose([
#     transforms.Resize((224, 224)),
#     transforms.ToTensor(),
#     transforms.Normalize(
#         (0.48145466, 0.4578275, 0.40821073),
#         (0.26862954, 0.26130258, 0.27577711),
#     )
# ])

# dataset = AffectNetImages(IMG_ROOT, transform)
# loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)

# # =========================================================
# # TRUE LABELS
# # =========================================================
# y_true = pd.read_csv(LABEL_CSV)["expression_value"].to_numpy()
# assert len(y_true) == len(dataset), "ERROR: CSV labels and image count mismatch!"

# # =========================================================
# # LOAD MODEL
# # =========================================================
# class Args:
#     load_model = "CLIP_B32"
#     batch_size = 64

# args = Args()
# device = "cuda" if torch.cuda.is_available() else "cpu"

# model = ExpCLIP_Test(args).to(device)
# ckpt = torch.load(CHECKPOINT_PATH, map_location=device)
# model.load_state_dict(ckpt["model_state"], strict=False)
# model.eval()

# # =========================================================
# # METRICS
# # =========================================================
# def compute_metrics(y_true, preds):
#     cm = confusion_matrix(y_true, preds)
#     recalls = []

#     for i in range(8):
#         total = cm[i].sum()
#         recalls.append(cm[i, i] / total if total > 0 else 0)

#     UAR = np.mean(recalls) * 100
#     WAR = np.trace(cm) / np.sum(cm) * 100

#     return UAR, WAR, cm


# # =========================================================
# # FINAL REPORT INIT
# # =========================================================
# REPORT_FILE = os.path.join(SAVE_DIR, "AffectNet_5Expressions_Report.txt")
# with open(REPORT_FILE, "w", encoding="utf-8") as f:
#     f.write("AffectNet Auto 5-Prompt Evaluation\n\n")


# # =========================================================
# # RUN ALL 5 PROMPTS AUTOMATICALLY
# # =========================================================
# for prompt_name, text_list in PROMPTS.items():

#     print(f"\n=== Testing Prompt: {prompt_name} ===")

#     preds = np.zeros(len(dataset), dtype=int)

#     with torch.no_grad():
#         for imgs, idxs in loader:

#             imgs = imgs.to(device)

#             logit_scale, image_features, text_features = model(
#                 imgs,
#                 text_list,
#                 mode_task="Static_FER"
#             )

#             logits = logit_scale * (image_features @ text_features.T)
#             batch_preds = torch.argmax(logits, dim=1).cpu().numpy()

#             preds[idxs] = batch_preds

#     # Save predictions
#     safe = prompt_name.replace(" ", "_")
#     np.save(os.path.join(SAVE_DIR, f"preds_{safe}.npy"), preds)

#     # Metrics
#     UAR, WAR, cm = compute_metrics(y_true, preds)

#     # Confusion Matrix Image
#     plt.figure(figsize=(8, 6))
#     sns.heatmap(
#         cm,
#         annot=True,
#         fmt="d",
#         cmap="Blues",
#         xticklabels=EMOTIONS,
#         yticklabels=EMOTIONS,
#     )
#     plt.title(f"{prompt_name}  |  UAR {UAR:.2f}, WAR {WAR:.2f}")
#     plt.savefig(os.path.join(SAVE_DIR, f"CM_{safe}.png"))
#     plt.close()

#     # Save CM array
#     np.save(os.path.join(SAVE_DIR, f"cm_{safe}.npy"), cm)

#     # Append to report
#     with open(REPORT_FILE, "a", encoding="utf-8") as f:
#         f.write("**************************************************************************\n")
#         f.write(f"Zero-shot Prompt Type: {prompt_name}\n")
#         f.write(f"UAR/WAR: {UAR:.2f}/{WAR:.2f}\n")
#         f.write("**************************************************************************\n")
#         f.write(pd.DataFrame(cm, index=EMOTIONS, columns=EMOTIONS).to_string())
#         f.write("\n\n")

# print("\nALL 5 PROMPTS COMPLETE!")
# print(f"Results saved in: {SAVE_DIR}")

import os
import torch
import numpy as np
import pandas as pd
from PIL import Image
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from tqdm import tqdm

from models.Exp_CLIP import ExpCLIP_Test
from models.clip import clip


# ===================================================================
# PATHS
# ===================================================================
BASE_DIR = r"E:\LLM FYP\Exp-CLIP-main\datasets\AffectNet"
IMG_ROOT = os.path.join(BASE_DIR, "images")
LABEL_CSV = os.path.join(BASE_DIR, "expression_values_sorted (1).csv")
RESULT_DIR = os.path.join(BASE_DIR, "Results")
CHECKPOINT_PATH = r"E:\LLM FYP\Exp-CLIP-main\myproject_checkpoint\CAERS_run1-epoch4.pth"

os.makedirs(RESULT_DIR, exist_ok=True)


# ===================================================================
# PROMPTS
# ===================================================================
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

EMOTIONS = [
    "Neutral", "Happy", "Sad", "Surprise",
    "Fear", "Disgust", "Anger", "Contempt"
]


# ===================================================================
# DATASET
# ===================================================================
class AffectNetImages(Dataset):
    def __init__(self, root, transform=None):
        self.transform = transform
        valid_ext = (".jpg", ".jpeg", ".png", ".bmp")

        # RECURSIVE LOAD (in case images in subfolders)
        self.paths = []
        for r, d, files in os.walk(root):
            for f in files:
                if f.lower().endswith(valid_ext):
                    self.paths.append(os.path.join(r, f))

        self.paths.sort()

    def __len__(self):
        return len(self.paths)

    def load_safe(self, path):
        try:
            return Image.open(path).convert("RGB")
        except:
            print(f"[WARNING] Corrupted image skipped: {path}")
            return Image.new("RGB", (224, 224), (0, 0, 0))

    def __getitem__(self, idx):
        img = self.load_safe(self.paths[idx])
        if self.transform:
            img = self.transform(img)
        return img, idx


# ===================================================================
# TRANSFORMS
# ===================================================================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.48145466, 0.4578275, 0.40821073),
        (0.26862954, 0.26130258, 0.27577711)
    )
])

dataset = AffectNetImages(IMG_ROOT, transform)
loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)

y_true = pd.read_csv(LABEL_CSV)["expression_value"].to_numpy()
assert len(y_true) == len(dataset)


# ===================================================================
# LOAD MODEL (CLIP-B32)
# ===================================================================
class Args:
    load_model = "CLIP_B32"
    batch_size = 64

args = Args()
device = "cuda" if torch.cuda.is_available() else "cpu"

model = ExpCLIP_Test(args).to(device)
ckpt = torch.load(CHECKPOINT_PATH, map_location=device)
model.load_state_dict(ckpt["model_state"], strict=False)
model.eval()


# ===================================================================
# METRICS
# ===================================================================
def compute_metrics(true, pred):
    cm = confusion_matrix(true, pred)
    recalls = [(cm[i, i] / cm[i].sum()) if cm[i].sum() > 0 else 0 for i in range(8)]
    UAR = np.mean(recalls) * 100
    WAR = np.trace(cm) / np.sum(cm) * 100
    return UAR, WAR, cm


# ===================================================================
# TEST FUNCTION (CLIP-only with projection)
# ===================================================================
def test_prompt(prompt_name, text_list):

    print(f"\n=== Testing Prompt: {prompt_name} ===")

    # TEXT FEATURES with projection
    with torch.no_grad():
        text_tokens = clip.tokenize(text_list, truncate=True).cuda()
        txt_feat = model.clip_model.encode_text(text_tokens)
        txt_feat = txt_feat.float()
        txt_feat = model.projection_head(txt_feat)   # IMPORTANT FIX
        txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)

    preds = np.zeros(len(dataset), dtype=int)

    # IMAGE FEATURES
    with torch.no_grad():
        progress = tqdm(loader, desc=f"Processing {prompt_name}", ncols=100)

        for imgs, idxs in progress:
            imgs = imgs.to(device)

            img_feat = model.clip_model.encode_image(imgs)
            img_feat = img_feat.float()
            img_feat = model.projection_head(img_feat)  # same space as text
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)

            logit_scale = model.clip_model.logit_scale.exp()
            logits = logit_scale * (img_feat @ txt_feat.T)

            preds[idxs] = torch.argmax(logits, dim=1).cpu().numpy()

    # SAVE RESULTS
    safe = prompt_name.replace(" ", "_")
    np.save(os.path.join(RESULT_DIR, f"preds_{safe}.npy"), preds)

    UAR, WAR, cm = compute_metrics(y_true, preds)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=EMOTIONS, yticklabels=EMOTIONS)
    plt.title(f"{prompt_name} | UAR: {UAR:.2f} | WAR: {WAR:.2f}")
    plt.savefig(os.path.join(RESULT_DIR, f"CM_{safe}.png"))
    plt.close()

    np.save(os.path.join(RESULT_DIR, f"cm_{safe}.npy"), cm)

    with open(os.path.join(RESULT_DIR, "Report.txt"), "a", encoding="utf-8") as f:
        f.write("**************************************************************************\n")
        f.write(f"Prompt: {prompt_name}\n")
        f.write(f"UAR: {UAR:.2f}  WAR: {WAR:.2f}\n")
        f.write("**************************************************************************\n")
        f.write(pd.DataFrame(cm, index=EMOTIONS, columns=EMOTIONS).to_string())
        f.write("\n\n")

    print(f"Finished: {prompt_name}")


# ===================================================================
# MENU
# ===================================================================
print("\nChoose which prompt to test:\n")
print("1) Class Name")
print("2) An Expression of Name")
print("3) A Photo of A Face with An Expression")
print("4) Expression Ensemble Five")
print("5) Expression Ensemble Ten")
print("6) Run ALL")

choice = input("\nEnter choice: ").strip()

mapping = {
    "1": "Class Name",
    "2": "An Expression of Name",
    "3": "A Photo of A Face with An Expression of Name",
    "4": "Expression Ensemble Five",
    "5": "Expression Ensemble Ten"
}

if choice in mapping:
    test_prompt(mapping[choice], PROMPTS[mapping[choice]])

elif choice == "6":
    print("\nRunning ALL prompts...")
    for p in PROMPTS:
        test_prompt(p, PROMPTS[p])

else:
    print("Invalid choice.")
