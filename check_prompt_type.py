import torch

ckpt_path = r"E:\LLM FYP\Exp-CLIP-main\myproject_checkpoint\CAERS_run1-model.pth"

# Load model checkpoint
state = torch.load(ckpt_path, map_location="cpu")

print("✅ Keys related to 'prompt' found in checkpoint:\n")

for k in state.keys():
    if "prompt" in k.lower():
        print("  ", k)

print("\n🔍 Total keys:", len(state.keys()))
