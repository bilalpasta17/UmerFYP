import os
import time
import datetime
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import torch.backends.cudnn as cudnn
from models.clip.clip import load, tokenize
from models.Exp_CLIP import ExpCLIP_Train

# -------------------- CONFIG --------------------
class Args:
    load_model = "CLIP_B32"
    workers = 0
    epochs = 5
    batch_size = 128
    lr = 0.001
    weight_decay = 0.0001
    momentum = 0.9
    print_freq = 10
    seed = 1
    job_id = "CAERS_run1"
    dataset_root = r"E:\\LLM FYP\\Exp-CLIP-main\\datasets\\CAER-S\\train"
    save_dir = r"E:\\LLM FYP\\Exp-CLIP-main\\myproject_checkpoint"

args = Args()

# -------------------- SETUP --------------------
torch.manual_seed(args.seed)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True

# -------------------- DATA --------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize((0.48145466, 0.4578275, 0.40821073),
                         (0.26862954, 0.26130258, 0.27577711))
])
train_dataset = datasets.ImageFolder(args.dataset_root, transform=transform)
train_loader = data.DataLoader(train_dataset, batch_size=args.batch_size,
                               shuffle=True, num_workers=args.workers,
                               pin_memory=True)

# -------------------- LOAD CLIP --------------------
clip_model, _ = load("ViT-B/32", device="cpu", jit=False)
clip_model = clip_model.to(device)
clip_model.eval()

# -------------------- MODEL --------------------
model = ExpCLIP_Train(args).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=args.lr,
                      momentum=args.momentum, weight_decay=args.weight_decay)

# -------------------- PROMPT DETECTION --------------------
def detect_prompt_type(state_dict):
    for k in state_dict.keys():
        k_lower = k.lower()
        if any(term in k_lower for term in ["prompt_type", "prompt_text", "ctx_init",
                                            "learnable_prompt", "prompt_embedding"]):
            return k
    return "Expression Ensemble Ten"

state_dict = clip_model.state_dict() if hasattr(clip_model, "state_dict") else {}
prompt_type = detect_prompt_type(state_dict)
print(f"🎯 Detected Prompt Type for Training: {prompt_type}")

# -------------------- CLASS PROMPTS --------------------
CLASSES = ['Surprise', 'Fear', 'Disgust', 'Happy', 'Sad', 'Anger', 'Neutral']
with torch.no_grad():
    text_tokens = tokenize([f"a photo of a face showing {c} emotion" for c in CLASSES]).to(device)
    text_features = clip_model.encode_text(text_tokens)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)

# -------------------- METRICS (WAR/UAR) --------------------
def compute_metrics(logits, labels):
    preds = torch.argmax(logits, dim=1)
    correct = (preds == labels).sum().item()
    total = labels.size(0)
    acc = correct / total if total > 0 else 0

    num_classes = logits.size(1)
    recalls = []
    for c in range(num_classes):
        idx = labels == c
        if idx.sum() > 0:
            recalls.append((preds[idx] == labels[idx]).sum().item() / idx.sum().item())
    uar = sum(recalls) / len(recalls) if recalls else 0
    return acc * 100, uar * 100

# -------------------- SAVE CHECKPOINT --------------------
def save_checkpoint(epoch):
    os.makedirs(args.save_dir, exist_ok=True)
    save_path = os.path.join(args.save_dir, f"{args.job_id}-epoch{epoch}.pth")
    torch.save({
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "prompt_type": prompt_type,
        "config": vars(args)
    }, save_path)
    print(f"💾 Saved checkpoint: {save_path}")

# -------------------- LOG FILE --------------------
os.makedirs(args.save_dir, exist_ok=True)
log_file = os.path.join(args.save_dir, f"{args.job_id}_training_results.txt")
with open(log_file, 'w') as f:
    f.write(f"Training Log - {datetime.datetime.now()}\n")
    f.write(f"Prompt Type: {prompt_type}\n\n")

# -------------------- MAIN TRAIN LOOP --------------------
def main():
    print(f"\nTraining Date: {datetime.datetime.now().strftime('%y-%m-%d %H:%M')}")
    print("************************")
    print(f"workers = {args.workers}\nepochs = {args.epochs}\n"
          f"batch_size = {args.batch_size}\nlr = {args.lr}\n"
          f"weight_decay = {args.weight_decay}\nprint_freq = {args.print_freq}\n"
          f"seed = {args.seed}\njob_id = {args.job_id}\nload_model = {args.load_model}")
    print("************************")
    print(f"Prompt Type for this training: {prompt_type}")
    print("************************")

    for epoch in range(args.epochs):
        model.train()
        total_loss, total_acc, total_uar = 0, 0, 0
        total_batches = len(train_loader)

        for i, (images, labels) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()

            # Forward pass
            _, logits_per_image, _ = model(images)
            logits = logits_per_image

            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            acc, uar = compute_metrics(logits, labels)
            total_loss += loss.item()
            total_acc += acc
            total_uar += uar

            if i % args.print_freq == 0:
                print(f"Epoch [{epoch}][{i}/{total_batches}]  "
                      f"Loss {loss.item():.4f}  WAR {acc:.2f}%  UAR {uar:.2f}%")

        avg_loss = total_loss / total_batches
        avg_war = total_acc / total_batches
        avg_uar = total_uar / total_batches
        print(f"✅ Epoch {epoch} | Loss={avg_loss:.4f}, WAR={avg_war:.2f}%, UAR={avg_uar:.2f}%")

        with open(log_file, 'a') as f:
            f.write(f"Epoch {epoch}: Loss={avg_loss:.4f}, WAR={avg_war:.2f}%, UAR={avg_uar:.2f}%\n")

        save_checkpoint(epoch)

    print("🎉 Training Completed Successfully!")
    print(f"Prompt Type Logged: {prompt_type}")
    with open(log_file, 'a') as f:
        f.write("\nTraining Completed Successfully!\n")
        f.write(f"Final Prompt Type: {prompt_type}\n")

if __name__ == "__main__":
    main()


