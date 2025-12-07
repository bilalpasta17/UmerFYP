import torch
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import torchvision.datasets as datasets

from models.BLIP2_T5 import get_blip2t5_model, get_tokens

import warnings
warnings.filterwarnings("ignore", category=UserWarning)

# ---------- settings ----------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# your dataset folder (already has Anger/Disgust/.../Surprise)
DATA_ROOT = r"E:\LLM FYP\Exp-CLIP-main\datasets\CAER-S\test"

# instruction like in the paper
INSTRUCTION = "Describe the facial actions of the person in the image."

BATCH_SIZE = 1   # keep small to avoid OOM
# ------------------------------


def main():
    print("Using device:", device)

    # 1) load BLIP2-T5 model
    blip2 = get_blip2t5_model(device)

    # 2) build tokens for the instruction
    tokens = get_tokens(
        INSTRUCTION,
        blip2.t5_tokenizer,
        BATCH_SIZE,
        device
    )

    # 3) dataset & loader (only resizing + ToTensor, same as training)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    dataset = datasets.ImageFolder(DATA_ROOT, transform=transform)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE,
                        shuffle=False, num_workers=2)

    print("Number of images:", len(dataset))

    # 4) run BLIP2 generate
    with torch.no_grad():
        for i, (images, targets) in enumerate(loader):
            images = images.to(device)

            # BLIP2 expects a dict with "image" and "tokens"
            # generate() returns (generated_text, text_features)
            generated_text, _ = blip2.generate({
                "image": images,
                "tokens": tokens
            })

            # dataset.samples contains (path, label) tuples
            for b in range(images.size(0)):
                img_path = dataset.samples[i * BATCH_SIZE + b][0]
                desc = generated_text[b] if isinstance(generated_text, list) else generated_text
                print(f"\nImage {i * BATCH_SIZE + b}: {img_path}")
                print("Description:", desc)

            # optional: stop after, say, 20 images
            # if i * BATCH_SIZE >= 20:
            #     break


if __name__ == "__main__":
    main()
