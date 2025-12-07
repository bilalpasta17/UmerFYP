import torch
from models.llm_templates import LLM_Template_Generator
from models.Exp_CLIP_Test import ExpCLIP_Test

# STEP 1 — Generate templates ONCE
llm = LLM_Template_Generator()
templates = llm.generate()

print("\n=== GENERATED TEMPLATES ===")
for t in templates:
    print("-", t)

# STEP 2 — Load ExpCLIP with trained projection head
projection_head_path = r"./checkpoint/CAERS_run1.pth"
model = ExpCLIP_Test(templates, projection_head_path)
model.eval()

# STEP 3 — Test image
image_path = r"E:\LLM FYP\Exp-CLIP-main\datasets\CAER-S\test_Affecnet\25.jpg"

prompt, conf = model(image_path)

print("\n====================================")
print("Image:", image_path)
print("Predicted Template:", prompt)
print(f"Confidence: {conf:.2f}%")
print("====================================")
