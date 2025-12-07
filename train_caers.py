# import argparse
# import os
# import time
# import torch
# import torch.nn as nn
# import torch.backends.cudnn as cudnn
# import torch.optim
# import torch.utils.data
# import torchvision.transforms as transforms
# import torchvision.datasets as datasets
# import numpy as np
# import datetime
# import random
# import warnings
# import matplotlib
# matplotlib.use('Agg')
# import matplotlib.pyplot as plt

# from models.Exp_CLIP import ExpCLIP_Train   # ✅ Only need this

# warnings.filterwarnings("ignore", category=UserWarning)
# os.environ["TOKENIZERS_PARALLELISM"] = "false"

# parser = argparse.ArgumentParser()
# # parser.add_argument('--workers', type=int, default=2)   # ✅ adjusted
# # parser.add_argument('--epochs', type=int, default=5)   # ✅ adjusted
# # parser.add_argument('--batch-size', type=int, default=8)
# # parser.add_argument('--lr', type=float, default=1e-3)
# # parser.add_argument('--weight-decay', type=float, default=1e-4)
# # parser.add_argument('--momentum', type=float, default=0.9)
# # parser.add_argument('--print-freq', type=int, default=10)
# # parser.add_argument('--milestones', nargs='+', type=int, default=[5, 8])
# # parser.add_argument('--seed', type=int, default=42)
# # parser.add_argument('--job-id', type=str, default="CAERS_run1")
# # parser.add_argument('--load-model', type=str, default="CLIP_B32")
# parser.add_argument('--workers', type=int, default=8)
# parser.add_argument('--epochs', type=int, default=5)
# parser.add_argument('--batch-size', type=int, default=16)
# parser.add_argument('--lr', type=float, default=1e-3)
# parser.add_argument('--weight-decay', type=float, default=1e-4)
# parser.add_argument('--momentum', type=float, default=0.9)
# parser.add_argument('--print-freq', type=int, default=10)
# parser.add_argument('--milestones', nargs='+', type=int, default=[30])
# parser.add_argument('--seed', type=int, default=1)
# parser.add_argument('--job-id', type=str, default="CAERS_run1")
# parser.add_argument('--load-model', type=str, default="CLIP_B32")

# args = parser.parse_args()

# # fix random seed
# random.seed(args.seed)
# np.random.seed(args.seed)
# torch.manual_seed(args.seed)
# torch.cuda.manual_seed_all(args.seed)

# now = datetime.datetime.now()
# print("Training date:", now.strftime("%y-%m-%d %H:%M"))

# print('************************')
# for k, v in vars(args).items():
#     print(k, '=', v)
# print('************************')


# def main():
#     log_txt_path = './myproject_log/' + args.job_id + '-log.txt'
#     log_curve_path = './myproject_log/' + args.job_id + '-log.png'
#     checkpoint_path = './myproject_checkpoint/' + args.job_id

#     os.makedirs('./myproject_log', exist_ok=True)
#     os.makedirs('./myproject_checkpoint', exist_ok=True)

#     # dataset path
#     base_path = r"E:\LLM FYP\Exp-CLIP-main\datasets\CAER-S"
#     train_data_file_path = os.path.join(base_path, "train")

#     recorder = RecorderMeter(args.epochs)

#     # model
#     model = ExpCLIP_Train(args)
#     model = torch.nn.DataParallel(model).cuda()

#     criterion = nn.CrossEntropyLoss().cuda()
#     optimizer = torch.optim.SGD(
#         [{"params": model.module.projection_head.parameters(), "lr": args.lr}],
#         lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay
#     )
#     scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=args.milestones, gamma=0.1)
#     cudnn.benchmark = True

#     # dataset loading
#     transform = transforms.Compose([
#         transforms.Resize((224, 224)),
#         transforms.ToTensor()
#     ])

#     full_   ataset = datasets.ImageFolder(train_data_file_path, transform)

#     # ✅ Split into train (80%) and val (20%)
#     val_size = int(0.2 * len(full_dataset))
#     train_size = len(full_dataset) - val_size
#     train_dataset, val_dataset = torch.utils.data.random_split(full_dataset, [train_size, val_size])

#     train_loader = torch.utils.data.DataLoader(
#         train_dataset,
#         batch_size=args.batch_size,
#         shuffle=True,
#         num_workers=args.workers,
#         pin_memory=True,
#         drop_last=True
#     )
#     val_loader = torch.utils.data.DataLoader(
#         val_dataset,
#         batch_size=args.batch_size,
#         shuffle=False,
#         num_workers=args.workers,
#         pin_memory=True,
#         drop_last=False
#     )

#     # training loop
#     for epoch in range(args.epochs):
#         inf = f"******************** {epoch} ********************"
#         start_time = time.time()
#         current_lr = optimizer.state_dict()['param_groups'][0]['lr']
#         with open(log_txt_path, 'a') as f:
#             f.write(inf + '\n')
#             print(inf)
#             f.write('Current learning rate: ' + str(current_lr) + '\n')

#         train_acc, train_los = run_epoch(train_loader, model, criterion, optimizer, epoch, args, log_txt_path, train=True)
#         val_acc, val_los     = run_epoch(val_loader, model, criterion, None, epoch, args, log_txt_path, train=False)

#         scheduler.step()

#         epoch_time = time.time() - start_time
#         recorder.update(epoch, train_los, train_acc, val_los, val_acc)
#         recorder.plot_curve(log_curve_path)
#         print(f'Train Acc: {train_acc.item():.3f}, Val Acc: {val_acc.item():.3f}')
#         print('Epoch time: {:.2f}s'.format(epoch_time))
#         with open(log_txt_path, 'a') as f:
#             f.write(f'Train Acc: {train_acc.item():.3f}, Val Acc: {val_acc.item():.3f}\n')
#             f.write('Epoch time: ' + str(epoch_time) + 's\n')

#     checkpoint_name = checkpoint_path + '-model.pth'
#     torch.save(model.module.state_dict(), checkpoint_name)


# def run_epoch(loader, model, criterion, optimizer, epoch, args, log_txt_path, train=True):
#     mode = "Train" if train else "Val"
#     losses = AverageMeter(f'{mode} Loss', '.4f')
#     top1 = AverageMeter(f'{mode} Acc', '.3f')
#     progress = ProgressMeter(len(loader), [losses, top1],
#                              prefix=f"{mode} Epoch: [{epoch}]",
#                              log_txt_path=log_txt_path)

#     if train:
#         model.train()
#     else:
#         model.eval()

#     for i, (images, targets) in enumerate(loader):
#         images = images.cuda()
#         targets = targets.cuda()

#         with torch.set_grad_enabled(train):
#             _, logits, _ = model(images)
#             loss = criterion(logits, targets)

#             acc1, _ = accuracy(logits, targets, topk=(1, 5))
#             losses.update(loss.item(), images.size(0))
#             top1.update(acc1[0], images.size(0))

#             if train:
#                 optimizer.zero_grad()
#                 loss.backward()
#                 optimizer.step()

#         if i % args.print_freq == 0:
#             progress.display(i)

#     return top1.avg, losses.avg


# class AverageMeter(object):
#     def __init__(self, name, fmt='.4f'):
#         self.name = name
#         self.fmt = fmt
#         self.reset()
#     def reset(self):
#         self.val = 0
#         self.avg = 0
#         self.sum = 0
#         self.count = 0
#     def update(self, val, n=1):
#         self.val = val
#         self.sum += val * n
#         self.count += n
#         self.avg = self.sum / self.count
#     def __str__(self):
#         fmtstr = '{name} {val:' + self.fmt + '} ({avg:' + self.fmt + '})'
#         return fmtstr.format(name=self.name, val=self.val, avg=self.avg)


# class ProgressMeter(object):
#     def __init__(self, num_batches, meters, prefix="", log_txt_path=""):
#         self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
#         self.meters = meters
#         self.prefix = prefix
#         self.log_txt_path = log_txt_path
#     def display(self, batch):
#         entries = [self.prefix + self.batch_fmtstr.format(batch)] + [str(m) for m in self.meters]
#         print_txt = '\t'.join(entries)
#         print(print_txt)
#         with open(self.log_txt_path, 'a') as f:
#             f.write(print_txt + '\n')
#     def _get_batch_fmtstr(self, num_batches):
#         num_digits = len(str(num_batches // 1))
#         fmt = '{:' + str(num_digits) + 'd}'
#         return '[' + fmt + '/' + fmt.format(num_batches) + ']'


# def accuracy(output, target, topk=(1,)):
#     with torch.no_grad():
#         maxk = max(topk)
#         batch_size = target.size(0)
#         _, pred = output.topk(maxk, 1, True, True)
#         pred = pred.t()
#         correct = pred.eq(target.view(1, -1).expand_as(pred))
#         res = []
#         for k in topk:
#             correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
#             res.append(correct_k.mul_(100.0 / batch_size))
#         return res


# class RecorderMeter(object):
#     def __init__(self, total_epoch):
#         self.reset(total_epoch)
#     def reset(self, total_epoch):
#         self.total_epoch = total_epoch
#         self.current_epoch = 0
#         self.epoch_losses = np.zeros((self.total_epoch, 4), dtype=np.float32)  # train+val
#         self.epoch_accuracy = np.zeros((self.total_epoch, 4), dtype=np.float32)
#     def update(self, idx, train_loss, train_acc, val_loss, val_acc):
#         self.epoch_losses[idx, 0] = train_loss * 50
#         self.epoch_losses[idx, 1] = val_loss * 50
#         self.epoch_accuracy[idx, 0] = train_acc
#         self.epoch_accuracy[idx, 1] = val_acc
#         self.current_epoch = idx+1
#     def plot_curve(self, save_path):
#         fig = plt.figure(figsize=(20, 10))
#         x_axis = np.arange(self.total_epoch)
#         plt.xlim(0, self.total_epoch)
#         plt.ylim(0, 100)
#         plt.grid()
#         plt.plot(x_axis, self.epoch_accuracy[:, 0], 'g-', label='train-acc', lw=2)
#         plt.plot(x_axis, self.epoch_accuracy[:, 1], 'b-', label='val-acc', lw=2)
#         plt.plot(x_axis, self.epoch_losses[:, 0], 'g:', label='train-loss-x50', lw=2)
#         plt.plot(x_axis, self.epoch_losses[:, 1], 'b:', label='val-loss-x50', lw=2)
#         plt.legend(loc=4)
#         plt.xlabel('Epoch')
#         plt.ylabel('Accuracy / Loss')
#         if save_path is not None:
#             fig.savefig(save_path, dpi=80, bbox_inches='tight')
#         plt.close(fig)


# if __name__ == '__main__':
#     main()


# import os
# import torch
# import torch.nn as nn
# import torchvision.transforms as transforms
# from torch.utils.data import DataLoader
# from torchvision.datasets import ImageFolder
# from tqdm import tqdm
# from models.Exp_CLIP import ExpCLIP_Train


# # ============================
# # SETTINGS
# # ============================
# DATASET_DIR = r"E:\LLM FYP\Exp-CLIP-main\datasets\CAERS\train"
# SAVE_PATH = r"E:\LLM FYP\Exp-CLIP-main\myproject_checkpoint\CAERS-MODEL-FINAL.pth"

# EPOCHS = 5
# BATCH_SIZE = 16
# LR = 1e-3
# NUM_WORKERS = 0


# class Args:
#     load_model = "CLIP_B32"


# args = Args()


# # ============================
# # DATASET & TRANSFORMS
# # ============================
# transform = transforms.Compose([
#     transforms.Resize((224, 224)),
#     transforms.ToTensor(),
#     transforms.Normalize(
#         (0.48145466, 0.4578275, 0.40821073),
#         (0.26862954, 0.26130258, 0.27577711)
#     )
# ])

# dataset = ImageFolder(DATASET_DIR, transform)
# loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
#                     num_workers=NUM_WORKERS)


# # ============================
# # MODEL SETUP
# # ============================
# device = "cuda" if torch.cuda.is_available() else "cpu"
# model = ExpCLIP_Train(args).to(device)

# criterion = nn.CrossEntropyLoss()
# optimizer = torch.optim.Adam(model.projection_head.parameters(), lr=LR)


# # ============================
# # TRAINING LOOP
# # ============================
# print("🚀 Starting training on CAERS for 10 epochs...\n")

# for epoch in range(EPOCHS):
#     model.train()
#     total_loss = 0
#     total_correct = 0
#     total_samples = 0

#     loop = tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS}")

#     for images, labels in loop:
#         images, labels = images.to(device), labels.to(device)

#         optimizer.zero_grad()

#         logit_scale, img_features, txt_features = model(images)
#         logits = logit_scale * img_features @ txt_features.T

#         loss = criterion(logits, labels)
#         loss.backward()
#         optimizer.step()

#         preds = torch.argmax(logits, dim=1)
#         correct = (preds == labels).sum().item()

#         total_loss += loss.item() * labels.size(0)
#         total_correct += correct
#         total_samples += labels.size(0)

#         loop.set_postfix(loss=loss.item(),
#                          acc=100 * total_correct / total_samples)

#     print(f"Epoch {epoch+1} Completed | Acc = {100*total_correct/total_samples:.2f}%")

# # SAVE MODEL
# torch.save(model.state_dict(), SAVE_PATH)
# print("\n🎉 Training complete!")
# print("Model saved to:", SAVE_PATH)

# if __name__ == '__main__':
#     import multiprocessing
#     multiprocessing.freeze_support()
#     main()


import os
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split
from torchvision.datasets import ImageFolder
from tqdm import tqdm
from models.Exp_CLIP import ExpCLIP_Train

#  FLAN-T5 (LLM) FOR DEBUGGING

from transformers import T5Tokenizer, T5ForConditionalGeneration

print("Loading FLAN-T5-Base (LLM) for expression description…")
llm_tokenizer = T5Tokenizer.from_pretrained("google/flan-t5-base")
llm_model = T5ForConditionalGeneration.from_pretrained("google/flan-t5-base")
llm_model.eval().to("cuda" if torch.cuda.is_available() else "cpu")

def llm_describe(label):
    """Use FLAN-T5 to generate a description of an emotion label."""
    prompt = f"Describe the facial expression for emotion: {label}"
    inputs = llm_tokenizer(prompt, return_tensors="pt").to(llm_model.device)
    output = llm_model.generate(**inputs, max_new_tokens=40)
    return llm_tokenizer.decode(output[0], skip_special_tokens=True)



DATASET_DIR = r"E:\LLM FYP\Exp-CLIP-main\datasets\CAERS\train"
SAVE_PATH = r"E:\LLM FYP\Exp-CLIP-main\myproject_checkpoint\CAERS-MODEL-FINAL.pth"

EPOCHS = 5
BATCH_SIZE = 16
LR = 1e-3
NUM_WORKERS = 0


class Args:
    load_model = "CLIP_B32"


args = Args()



transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.48145466, 0.4578275, 0.40821073),
        (0.26862954, 0.26130258, 0.27577711)
    )
])

dataset = ImageFolder(DATASET_DIR, transform)

# -------------------------------
# 80:20 TRAIN / VAL SPLIT
# -------------------------------
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=NUM_WORKERS)

val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=NUM_WORKERS)



device = "cuda" if torch.cuda.is_available() else "cpu"
model = ExpCLIP_Train(args).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.projection_head.parameters(), lr=LR)



print("\n🚀 Starting training on CAERS with 80:20 split...\n")

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    total_correct = 0
    total_samples = 0

    loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")

    for images, labels in loop:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()

        logit_scale, img_features, txt_features = model(images)
        logits = logit_scale * img_features @ txt_features.T

        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        preds = logits.argmax(dim=1)
        total_correct += (preds == labels).sum().item()
        total_loss += loss.item() * labels.size(0)
        total_samples += labels.size(0)

        loop.set_postfix(loss=loss.item(),
                         acc=100 * total_correct / total_samples)

    print(f"✔ Epoch {epoch+1} Train Acc = {100*total_correct/total_samples:.2f}%")

    
    model.eval()
    val_correct = 0
    val_samples = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)

            logit_scale, img_features, txt_features = model(images)
            logits = logit_scale * img_features @ txt_features.T

            preds = logits.argmax(dim=1)
            val_correct += (preds == labels).sum().item()
            val_samples += labels.size(0)

    val_acc = 100 * val_correct / val_samples
    print(f"📘 Validation Accuracy: {val_acc:.2f}%\n")

   
    label_name = dataset.classes[labels[0].item()]
    print("\n🧠 LLM Expression Description (FLAN-T5):")
    print("Emotion:", label_name)
    print("LLM says:", llm_describe(label_name))
    print("---------------------------------------------------")



torch.save(model.state_dict(), SAVE_PATH)
print("\n🎉 Training complete!")
print("Model saved to:", SAVE_PATH)
