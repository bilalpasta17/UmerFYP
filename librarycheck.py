# import numpy as np
# import cv2
# print("NumPy OK:", np.__version__)
# print("OpenCV OK:", cv2.__version__)
#from lavis.models import load_model_and_preprocess
#print("LAVIS WORKING!")

# import os
# print(os.getenv("HF_HOME"))
# print(os.getenv("TRANSFORMERS_CACHE"))
# print(os.getenv("HF_DATASETS_CACHE"))

# from lavis.models import load_model

# model = load_model("blip2_t5", "pretrain_flant5xl")

# print("Loaded T5:", model.t5_model.name_or_path)
# import numpy as np
# print("NumPy:", np.__version__)
# from lavis.models import load_model
# print("LAVIS OK!")

# from models.BLIP2_T5 import get_blip2t5_model

# print(">>> USING BLIP2_T5 FILE FROM:")
# import models.BLIP2_T5 as m
# print(m.__file__)

# from lavis.models import model_zoo

# print("Available LAVIS model types:")
# for name in model_zoo.list_all():
#     print(name)
# from lavis.common.registry import registry

# print("\n=== Registered Models in LAVIS ===\n")

# models = registry.list_models()
# for m in models:
#     print(m)

# from lavis.models import load_model_and_preprocess
# import torch

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# model, vis_processors, txt_processors = load_model_and_preprocess(
#     name="blip2_t5",
#     model_type="pretrain_flant5xl",
#     is_eval=True,
#     device=device
# )

# print("BLIP2-T5 loaded successfully!")  
# from lavis.models import model_zoo

# print("\n===== RAW MODEL_ZOO OBJECT =====")
# print(model_zoo)

# print("\n===== AVAILABLE MODELS (via list_models if available) =====")
# if hasattr(model_zoo, "list_models"):
#     print(model_zoo.list_models())
# else:
#     print("model_zoo.list_models() NOT AVAILABLE")

# print("\n===== SEARCHING FOR BLIP/BLIP2 REFERENCES =====")
# for attr in dir(model_zoo):
#     if "blip" in attr.lower():
#         print(attr)


# from lavis.models import model_zoo

# print("\n===== AVAILABLE BLIP2 MODELS =====")

# # blip2_opt
# print("\nBLIP2 OPT:")
# print("pretrain_opt2.7b")
# print("pretrain_opt6.7b")
# print("caption_coco_opt2.7b")
# print("caption_coco_opt6.7b")

# # blip2_t5
# print("\nBLIP2 T5:")
# print("pretrain_flant5xl")
# print("pretrain_flant5xxl")
# print("caption_coco_flant5xl")

# # blip2 (base)
# print("\nBLIP2 BASE:")
# print("pretrain")
# print("coco")


# import torch
# ckpt = torch.load(r"E:\LLM FYP\Exp-CLIP-main\myproject_checkpoint\CAERS_run1-epoch4.pth", map_location="cpu")
# print("Keys in checkpoint:", ckpt.keys())

import torch
ckpt = torch.load(r"E:\LLM FYP\Exp-CLIP-main\myproject_checkpoint\CAERS_run1-epoch4.pth", map_location="cpu")
print("Training config:", ckpt["config"])

