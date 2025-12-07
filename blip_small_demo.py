# from transformers import BlipProcessor, BlipForConditionalGeneration
# from PIL import Image
# import torch
# import os

# # -------- settings --------
# device = "cuda" if torch.cuda.is_available() else "cpu"

# # 🔴 YOUR FLAT FOLDER WITH ONLY IMAGES (no class subfolders)
# DATA_ROOT = r"E:\LLM FYP\Exp-CLIP-main\datasets\CAER-S\test_1"

# MAX_IMAGES = 10  # how many images to describe
# VALID_EXTS = [".jpg", ".jpeg", ".png", ".bmp"]
# # --------------------------

# print("Using device:", device)
# print("DATA_ROOT:", DATA_ROOT)

# # 1) load BLIP image captioning model
# processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
# model = BlipForConditionalGeneration.from_pretrained(
#     "Salesforce/blip-image-captioning-base"
# ).to(device)

# # 2) collect image paths (works for flat folder)
# image_paths = []
# for fname in os.listdir(DATA_ROOT):
#     ext = os.path.splitext(fname)[1].lower()
#     if ext in VALID_EXTS:
#         image_paths.append(os.path.join(DATA_ROOT, fname))

# image_paths = sorted(image_paths)[:MAX_IMAGES]

# print("Found", len(image_paths), "images")
# if len(image_paths) == 0:
#     print("👉 No images found. Check DATA_ROOT and file extensions.")
#     raise SystemExit

# # 3) run captioning
# for i, path in enumerate(image_paths):
#     image = Image.open(path).convert("RGB")

#     inputs = processor(image, return_tensors="pt").to(device)
#     out = model.generate(**inputs, max_new_tokens=30)

#     caption = processor.decode(out[0], skip_special_tokens=True)

#     print(f"\nImage {i}: {path}")
#     print("Description:", caption)


# from transformers import BlipProcessor, BlipForConditionalGeneration
# from PIL import Image
# import torch
# import os

# # -------- settings --------
# device = "cuda" if torch.cuda.is_available() else "cpu"

# # flat folder with your test_1 images
# DATA_ROOT = r"E:\LLM FYP\Exp-CLIP-main\datasets\CAER-S\test_1"

# MAX_IMAGES = 10  # how many images to describe
# VALID_EXTS = [".jpg", ".jpeg", ".png", ".bmp"]
# # --------------------------

# print("Using device:", device)
# print("DATA_ROOT:", DATA_ROOT)

# # 1) load BLIP image captioning model
# processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
# model = BlipForConditionalGeneration.from_pretrained(
#     "Salesforce/blip-image-captioning-base"
# ).to(device)

# # 2) collect image paths (flat folder)
# image_paths = []
# for fname in os.listdir(DATA_ROOT):
#     ext = os.path.splitext(fname)[1].lower()
#     if ext in VALID_EXTS:
#         image_paths.append(os.path.join(DATA_ROOT, fname))

# image_paths = sorted(image_paths)[:MAX_IMAGES]

# print("Found", len(image_paths), "images")
# if len(image_paths) == 0:
#     print("👉 No images found. Check DATA_ROOT and file extensions.")
#     raise SystemExit

# # 3) run captioning with an expression-focused prefix
# for i, path in enumerate(image_paths):
#     image = Image.open(path).convert("RGB")

#     # 🔥 Caption prefix – model will COMPLETE this
#     prefix = "a close-up face of a person who looks"

#     inputs = processor(
#         image,
#         text=prefix,
#         return_tensors="pt"
#     ).to(device)

#     out = model.generate(
#         **inputs,
#         max_new_tokens=20,
#         do_sample=True,      # use sampling so it doesn't just end
#         top_p=0.9,
#         top_k=50,
#     )

#     caption = processor.decode(out[0], skip_special_tokens=True)

#     print(f"\nImage {i}: {path}")
#     print("Description:", caption)


#flant5

# from transformers import BlipProcessor, BlipForConditionalGeneration
# from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
# from PIL import Image
# import torch
# import os

# # ===================== SETTINGS =====================

# device = "cuda" if torch.cuda.is_available() else "cpu"

# # Your flat test folder with aligned images
# DATA_ROOT = r"E:\LLM FYP\Exp-CLIP-main\datasets\CAER-S\test_1"

# MAX_IMAGES = 10
# VALID_EXTS = [".jpg", ".jpeg", ".png", ".bmp"]

# BLIP_MODEL = "Salesforce/blip-image-captioning-base"

# FLAN_MODEL = "google/flan-t5-base"

# # ================== LOAD MODELS =====================

# print("Using device:", device)
# print("DATA_ROOT:", DATA_ROOT)
# print("BLIP model:", BLIP_MODEL)
# print("Flan model:", FLAN_MODEL)

# # 1) BLIP image caption model
# blip_processor = BlipProcessor.from_pretrained(BLIP_MODEL)
# blip_model = BlipForConditionalGeneration.from_pretrained(
#     BLIP_MODEL
# ).to(device)

# # 2) Flan-T5 text model
# flan_tokenizer = AutoTokenizer.from_pretrained(FLAN_MODEL)
# flan_model = AutoModelForSeq2SeqLM.from_pretrained(
#     FLAN_MODEL
# ).to(device)

# # ================== COLLECT IMAGES ==================

# image_paths = []
# for fname in os.listdir(DATA_ROOT):
#     ext = os.path.splitext(fname)[1].lower()
#     if ext in VALID_EXTS:
#         image_paths.append(os.path.join(DATA_ROOT, fname))

# image_paths = sorted(image_paths)[:MAX_IMAGES]
# print("Found", len(image_paths), "images")
# if not image_paths:
#     print("No images found, check DATA_ROOT.")
#     raise SystemExit

# # ================== MAIN LOOP =======================

# for i, path in enumerate(image_paths):
#     image = Image.open(path).convert("RGB")

#     # ----- Step 1: BLIP caption, biased to expression -----
#     blip_prefix = "a close-up face of a person who looks"
#     blip_inputs = blip_processor(image, text=blip_prefix, return_tensors="pt").to(device)

#     blip_out = blip_model.generate(
#         **blip_inputs,
#         max_new_tokens=20,
#         do_sample=True,
#         top_p=0.9,
#         top_k=50,
#         repetition_penalty=1.05,
#     )
#     raw_caption = blip_processor.decode(blip_out[0], skip_special_tokens=True).strip()

#     # ----- Step 2: Flan-T5 -> detailed facial expression sentence -----
#     flan_prompt = (
#         "Describe ONLY the person's facial expression in one detailed sentence. "
#         "Focus on the eyes, eyebrows, and mouth. "
#         "Do NOT mention age, gender, clothes, or background. "
#         f"Caption: \"{raw_caption}\" "
#         "Emotion description:"
#     )

#     flan_inputs = flan_tokenizer(flan_prompt, return_tensors="pt").to(device)

#     flan_out = flan_model.generate(
#         **flan_inputs,
#         max_new_tokens=40,
#         min_new_tokens=15,
#         num_beams=4,
#         length_penalty=1.0,
#         no_repeat_ngram_size=3,
#     )
#     refined = flan_tokenizer.decode(flan_out[0], skip_special_tokens=True).strip()

#     # Cleanup: if it somehow echoes parts of the prompt, keep only the last part
#     for key in ["Emotion description:", "emotion description:", "Answer:", "answer:"]:
#         if key in refined:
#             refined = refined.split(key)[-1].strip()

#     # Remove extra quotes/spaces
#     refined = refined.strip('" ')

#     # If it still starts with "a close-up face...", rewrite to start with "The person"
#     lower_ref = refined.lower()
#     if "close - up face of a person" in lower_ref or "close-up face of a person" in lower_ref:
#         refined = refined.replace("a close - up face of a person who", "The person")
#         refined = refined.replace("a close-up face of a person who", "The person")
#         refined = refined.replace("A close - up face of a person who", "The person")
#         refined = refined.replace("A close-up face of a person who", "The person")

#     print(f"\nImage {i}: {path}")
#     print("LLM description:", refined)


import os
from PIL import Image
import torch
from transformers import Blip2Processor, Blip2ForConditionalGeneration

# ===================== SETTINGS =====================

# Use GPU if available
device = "cuda" if torch.cuda.is_available() else "cpu"

# Your folder with test images
DATA_ROOT = r"E:\LLM FYP\Exp-CLIP-main\datasets\CAER-S\test_1"

MAX_IMAGES = 10
VALID_EXTS = [".jpg", ".jpeg", ".png", ".bmp"]

# BLIP-2 model with Flan-T5-XL as the language model
MODEL_NAME = "Salesforce/blip2-flan-t5-xl"

# ================== LOAD MODEL ======================

print("Using device:", device)
print("DATA_ROOT:", DATA_ROOT)
print("Model:", MODEL_NAME)

# Processor + model
processor = Blip2Processor.from_pretrained(MODEL_NAME)

# Use float16 + device_map="auto" to save VRAM and offload if needed
model = Blip2ForConditionalGeneration.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    device_map="auto",       # lets HF decide GPU/CPU placement
)

model.eval()

# ================== COLLECT IMAGES ==================

image_paths = []
for fname in os.listdir(DATA_ROOT):
    ext = os.path.splitext(fname)[1].lower()
    if ext in VALID_EXTS:
        image_paths.append(os.path.join(DATA_ROOT, fname))

image_paths = sorted(image_paths)[:MAX_IMAGES]
print("Found", len(image_paths), "images")
if not image_paths:
    print("No images found, check DATA_ROOT.")
    raise SystemExit

# ================== MAIN LOOP =======================

for i, path in enumerate(image_paths):
    image = Image.open(path).convert("RGB")

    # Instruction for BLIP-2 (this is the "question"/prompt)
    question = (
        "Describe ONLY the person's facial expression in one detailed sentence. "
        "Focus on the eyes, eyebrows, and mouth, and clearly name the emotion. "
        "Do NOT mention age, gender, clothes, or background."
    )

    # Prepare inputs
    inputs = processor(image, question, return_tensors="pt").to(device, torch.float16)

    # Generate text
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=40,
            min_new_tokens=15,
            num_beams=4,
            length_penalty=1.0,
            no_repeat_ngram_size=3,
        )

    generated_text = processor.batch_decode(
        generated_ids, skip_special_tokens=True
    )[0].strip()

    print(f"\nImage {i}: {path}")
    print("LLM description:", generated_text)
