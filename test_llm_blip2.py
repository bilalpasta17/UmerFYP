import torch
from models.Exp_CLIP import ExpCLIP_Test

test_model = ExpCLIP_Test()
img = r"E:\LLM FYP\Exp-CLIP-main\datasets\CAER-S\test_Affecnet\25.jpg"

best_desc, conf = test_model(img)

print("\n====================================")
print("Image:", img)
print("Generated Description (LLM):")
print(best_desc)
print(f"Confidence: {conf:.2f}%")
print("====================================")
