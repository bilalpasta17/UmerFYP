# import torch
# from torch import nn
# from models.clip import clip



# # ===========================================================
# #   EXP-CLIP TRAIN MODEL  (for training projection head)
# # ===========================================================
# class ExpCLIP_Train(nn.Module):
#     def __init__(self, args):
#         super().__init__()

#         self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#         # -----------------------------
#         # Load CLIP Backbone
#         # -----------------------------
#         if args.load_model == "CLIP_B16":
#             self.clip_model, _ = clip.load("ViT-B/16", self.device)
#         elif args.load_model == "CLIP_L14":
#             self.clip_model, _ = clip.load("ViT-L/14", self.device)
#         else:
#             self.clip_model, _ = clip.load("ViT-B/32", self.device)

#         self.clip_model = self.clip_model.float()

#         # -----------------------------
#         # Projection Layer
#         # -----------------------------
#         embed_dim = 512 if args.load_model != "CLIP_L14" else 768
#         self.projection_head = nn.Linear(embed_dim, 512, bias=False).to(self.device)

#         # -----------------------------
#         # Emotion Prompts
#         # -----------------------------
#         self.emotion_prompts = [
#             "A photo of a face showing anger emotion",
#             "A photo of a face showing disgust emotion",
#             "A photo of a face showing fear emotion",
#             "A photo of a face showing happy emotion",
#             "A photo of a face showing sad emotion",
#             "A photo of a face showing surprise emotion",
#             "A photo of a face showing neutral emotion"
#         ]

#         # Encode text prompts ONCE
#         text_inputs = clip.tokenize(self.emotion_prompts).to(self.device)
#         text_features = self.clip_model.encode_text(text_inputs).float()
#         text_features = self.projection_head(text_features)
#         self.text_features = (text_features / text_features.norm(dim=-1, keepdim=True)).detach()


#     # ===========================================================
#     #   FIXED FORWARD PASS — Returning features NOT logits
#     # ===========================================================
#     def forward(self, image):
#         image = image.to(self.device)

#         # Image embedding
#         image_features = self.clip_model.encode_image(image).float()
#         image_features = self.projection_head(image_features)
#         image_features = image_features / image_features.norm(dim=-1, keepdim=True)

#         # Text embedding (precomputed)
#         text_features = self.text_features

#         # Logit scale
#         logit_scale = self.clip_model.logit_scale.exp()

#         # ⭐ FIXED: RETURN FEATURES (NOT LOGITS)
#         return logit_scale, image_features, text_features



# # ===========================================================
# #   EXP-CLIP TEST MODEL (zero-shot / inference)
# # ===========================================================
# class ExpCLIP_Test(nn.Module):
#     def __init__(self, args):
#         super().__init__()

#         self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#         if args.load_model == "CLIP_B16":
#             self.clip_model, _ = clip.load("ViT-B/16", self.device)
#         elif args.load_model == "CLIP_L14":
#             self.clip_model, _ = clip.load("ViT-L/14", self.device)
#         else:
#             self.clip_model, _ = clip.load("ViT-B/32", self.device)

#         self.clip_model = self.clip_model.float()

#         embed_dim = 512 if args.load_model != "CLIP_L14" else 768
#         self.projection_head = nn.Linear(embed_dim, 512, bias=False).to(self.device)


#     def forward(self, image, text=None):
#         image = image.to(self.device)

#         # Image forward
#         image_features = self.clip_model.encode_image(image).float()
#         image_features = self.projection_head(image_features)
#         image_features = image_features / image_features.norm(dim=-1, keepdim=True)

#         # Text prompts
#         if text is None:
#             text = [
#                 "A photo of a face showing anger emotion",
#                 "A photo of a face showing disgust emotion",
#                 "A photo of a face showing fear emotion",
#                 "A photo of a face showing happy emotion",
#                 "A photo of a face showing sad emotion",
#                 "A photo of a face showing surprise emotion",
#                 "A photo of a face showing neutral emotion"
#             ]

#         text_inputs = clip.tokenize(text).to(self.device)
#         text_features = self.clip_model.encode_text(text_inputs).float()
#         text_features = self.projection_head(text_features)
#         text_features = text_features / text_features.norm(dim=-1, keepdim=True)

#         logit_scale = self.clip_model.logit_scale.exp()
#         logits = logit_scale * image_features @ text_features.T

#         return logits

# import torch
# from torch import nn
# from .clip import clip
# from .BLIP2_T5 import *
# import torch.nn.functional as F


# # =================================================================
# # TRAINING MODEL
# # =================================================================
# class ExpCLIP_Train(nn.Module):
#     def __init__(self, args):
#         super().__init__()

#         device = torch.device("cuda") if torch.cuda.is_available() else "cpu"
#         self.blip_instruction = args.instruction

#         # ----------------------- CLIP MODEL -----------------------
#         if args.load_model == 'CLIP_B32':
#             self.clip_model, _ = clip.load("ViT-B/32", device)
#             clip_dim = 512
#         elif args.load_model == 'CLIP_B16':
#             self.clip_model, _ = clip.load("ViT-B/16", device)
#             clip_dim = 512
#         elif args.load_model == 'CLIP_L14':
#             self.clip_model, _ = clip.load("ViT-L/14", device)
#             clip_dim = 768

#         # ----------------------- Projection Head -----------------------
#         # CLIP image → 4096
#         self.image_projection = nn.Linear(clip_dim, 4096, bias=False)

#         # ----------------------- BLIP-2 MODEL -----------------------
#         self.blip2, self.vis, self.txt = get_blip2t5_model(device)
#         self.blip2.train()   # <--- REQUIRED or no gradients


#         # BLIP-2 Qformer outputs 768 → project to 4096
#         self.blip_text_proj = nn.Linear(768, 4096, bias=False)

#         self.tokens = None  # BLIP-2 text unused


#     def forward(self, image):

#         # =================================================================
#         # 1. CLIP IMAGE FEATURES → 4096
#         # =================================================================
#         img = self.clip_model.encode_image(image).float()
#         img = self.image_projection(img)
#         img = img / img.norm(dim=-1, keepdim=True)
#         image_features = img   # (B,4096)

#         # =================================================================
#         # 2. BLIP-2 QFORMER FEATURES → 768 → 4096
#         # =================================================================
#         _, blip_feat = self.blip2.generate({"image": image})
#         blip_feat = blip_feat.float()

#         # Project BLIP output to 4096
#         text_features = self.blip_text_proj(blip_feat)
#         text_features = text_features / text_features.norm(dim=-1, keepdim=True)

#         # =================================================================
#         # 3. LOGIT SCALE
#         # =================================================================
#         logit_scale = self.clip_model.logit_scale.exp()

#         return logit_scale, image_features, text_features



# # =================================================================
# # TESTING MODEL
# # =================================================================
# class ExpCLIP_Test(nn.Module):
#     def __init__(self, args):
#         super().__init__()

#         device = torch.device("cuda") if torch.cuda.is_available() else "cpu"

#         if args.load_model == 'CLIP_B32':
#             self.clip_model, _ = clip.load("ViT-B/32", device)
#             clip_dim = 512
#         elif args.load_model == 'CLIP_B16':
#             self.clip_model, _ = clip.load("ViT-B/16", device)
#             clip_dim = 512
#         elif args.load_model == 'CLIP_L14':
#             self.clip_model, _ = clip.load("ViT-L/14", device)
#             clip_dim = 768

#         # CLIP image/text → 4096
#         self.projection_head = nn.Linear(clip_dim, 4096, bias=False)


#     def forward(self, image, text=None, mode_task=None):

#         # -----------------------------------------------------------------
#         # IMAGE FEATURES → 4096-D
#         # -----------------------------------------------------------------
#         if mode_task == 'Static_FER':
#             img = self.clip_model.encode_image(image).float()
#             img = self.projection_head(img)
#             img = img / img.norm(dim=-1, keepdim=True)
#             image_features = img

#         elif mode_task == 'Dynamic_FER':
#             n, t, c, h, w = image.shape
#             image = image.contiguous().view(-1, c, h, w)
#             img = self.clip_model.encode_image(image).float()
#             img = self.projection_head(img)
#             img = img.reshape(n, t, -1)
#             img = torch.mean(img, dim=1)
#             img = img / img.norm(dim=-1, keepdim=True)
#             image_features = img

#         # -----------------------------------------------------------------
#         # TEXT FEATURES → 4096-D
#         # -----------------------------------------------------------------
#         text_tokenized = clip.tokenize(text, context_length=77, truncate=True).to("cuda")
#         txt = self.clip_model.encode_text(text_tokenized).float()
#         txt = self.projection_head(txt)
#         txt = txt / txt.norm(dim=-1, keepdim=True)
#         text_features = txt

#         logit_scale = self.clip_model.logit_scale.exp()

#         return logit_scale, image_features, text_features

# =======================
#   EXP-CLIP TEST (4096)
# =======================

import torch
from torch import nn
from .clip import clip


# ============================================================
# Projection Layer 512 → 512 (CLIP-B/32)
# ============================================================
class LinearProjection(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(512, 512, bias=False)

    def forward(self, x):
        return self.fc(x)


# ============================================================
# TRAINING MODEL (Used to train CAERS)
# ============================================================
class ExpCLIP_Train(nn.Module):
    def __init__(self, args):
        super().__init__()

        # Use GPU when available
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load CLIP backbone
        self.clip_model, _ = clip.load("ViT-B/32", self.device)
        self.clip_model = self.clip_model.float()

        # projection 512 → 512
        self.projection_head = LinearProjection().to(self.device)

        # Fixed prompts
        self.prompts = [
            "a face showing anger",
            "a face showing disgust",
            "a face showing fear",
            "a face showing happiness",
            "a face showing sadness",
            "a face showing surprise",
            "a face showing a neutral expression",
        ]

        # ============================================================
        # Precompute TEXT FEATURES on GPU (this fixes your error)
        # ============================================================
        tokens = clip.tokenize(self.prompts).to(self.device)

        # Encode using CLIP (GPU)
        txt_feat = self.clip_model.encode_text(tokens).float().to(self.device)

        # Project (GPU)
        txt_feat = self.projection_head(txt_feat).to(self.device)

        # Normalize (GPU)
        txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)

        # Save
        self.text_features = txt_feat.detach()


    # Forward pass used during CAERS training
    def forward(self, image):
        image = image.to(self.device)

        # Encode image with CLIP
        img_feat = self.clip_model.encode_image(image).float()
        img_feat = self.projection_head(img_feat)
        img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)

        logit_scale = self.clip_model.logit_scale.exp()

        return logit_scale, img_feat, self.text_features


# ============================================================
# TEST MODEL (Used for RAF testing)
# ============================================================
class ExpCLIP_Test(nn.Module):
    def __init__(self, args):
        super().__init__()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load CLIP backbone
        self.clip_model, _ = clip.load("ViT-B/32", self.device)
        self.clip_model = self.clip_model.float()

        # Projection used in training
        self.projection_head = LinearProjection().to(self.device)

    # Forward pass for testing
    def forward(self, image, text_prompts):

        image = image.to(self.device)

        # ------- Encode image -------
        img_feat = self.clip_model.encode_image(image).float()
        img_feat = self.projection_head(img_feat)
        img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)

        # ------- Encode text -------
        tokens = clip.tokenize(text_prompts).to(self.device)
        txt = self.clip_model.encode_text(tokens).float().to(self.device)
        txt = self.projection_head(txt).to(self.device)
        txt = txt / txt.norm(dim=-1, keepdim=True)

        # CLIP similarity
        logit_scale = self.clip_model.logit_scale.exp()
        logits = logit_scale * img_feat @ txt.T

        return logits

