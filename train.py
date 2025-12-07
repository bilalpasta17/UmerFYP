# import argparse
# import os
# import time
# import torch
# import torch.nn as nn
# import torch.backends.cudnn as cudnn
# import torch.utils.data
# import torchvision.transforms as transforms
# import torchvision.datasets as datasets
# from models.Exp_CLIP import ExpCLIP_Train
# import matplotlib
# matplotlib.use('Agg')
# import matplotlib.pyplot as plt
# import numpy as np
# import datetime
# import warnings
# warnings.filterwarnings("ignore", category=UserWarning)
# import random

# os.environ["TOKENIZERS_PARALLELISM"] = "false"


# # =========================
# # DEFAULT ARGUMENTS
# # =========================
# parser = argparse.ArgumentParser()
# parser.add_argument('--workers', type=int, default=2)
# parser.add_argument('--epochs', type=int, default=10)
# parser.add_argument('--batch-size', type=int, default=16)  # Good for GTX 1660 Ti
# parser.add_argument('--lr', type=float, default=1e-2)
# parser.add_argument('--weight-decay', type=float, default=1e-4)
# parser.add_argument('--momentum', type=float, default=0.9)
# parser.add_argument('--print-freq', type=int, default=10)
# parser.add_argument('--milestones', nargs='+', type=int, default=[5, 8])
# parser.add_argument('--seed', type=int, default=42)
# parser.add_argument('--job-id', type=str, default="CAERS_run1")
# parser.add_argument('--load-model', type=str, default=None)   # ViT-B/32
# args = parser.parse_args()



# # =========================
# # REPRODUCIBILITY
# # =========================
# random.seed(args.seed)
# np.random.seed(args.seed)
# torch.manual_seed(args.seed)
# torch.cuda.manual_seed(args.seed)
# torch.cuda.manual_seed_all(args.seed)

# print("Training started:", datetime.datetime.now().strftime("%y-%m-%d %H:%M"))
# print("========== ARGUMENTS ==========")
# for k, v in vars(args).items():
#     print(k, '=', v)
# print("================================")



# # =====================================================
# # MAIN
# # =====================================================
# def main():

#     os.makedirs("./log", exist_ok=True)
#     os.makedirs("./checkpoint", exist_ok=True)

#     log_txt_path = './log/' + args.job_id + '.txt'
#     log_curve_path = './log/' + args.job_id + '.png'
#     checkpoint_path = './checkpoint/' + args.job_id + ".pth"

#     # -----------------------------
#     # Load Dataset
#     # -----------------------------
#     train_path = r"E:\LLM FYP\Exp-CLIP-main\datasets\CAER-S\train"

#     transform = transforms.Compose([
#         transforms.Resize((224, 224)),
#         transforms.ToTensor(),
#     ])

#     train_dataset = datasets.ImageFolder(train_path, transform)
#     train_loader = torch.utils.data.DataLoader(
#         train_dataset,
#         batch_size=args.batch_size,
#         shuffle=True,
#         num_workers=args.workers,
#         pin_memory=True
#     )

#     num_classes = 7  # Anger, Disgust, Fear, Happy, Neutral, Sad, Surprise

#     # -----------------------------
#     # Model
#     # -----------------------------
#     model = ExpCLIP_Train(args)
#     model = torch.nn.DataParallel(model).cuda()

#     # Train only projection head
#     for name, p in model.named_parameters():
#         p.requires_grad = False
#     for name, p in model.named_parameters():
#         if "projection_head" in name:
#             p.requires_grad = True

#     criterion = nn.CrossEntropyLoss().cuda()
#     optimizer = torch.optim.SGD(
#         model.module.projection_head.parameters(),
#         lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay
#     )

#     scheduler = torch.optim.lr_scheduler.MultiStepLR(
#         optimizer, milestones=args.milestones, gamma=0.1
#     )

#     cudnn.benchmark = True

#     recorder = RecorderMeter(args.epochs)

#     # -----------------------------
#     # TRAIN LOOP
#     # -----------------------------
#     for epoch in range(args.epochs):
#         print(f"\n========== EPOCH {epoch} ==========")

#         acc, loss = train_one_epoch(train_loader, model, criterion, optimizer, epoch, log_txt_path)
#         scheduler.step()

#         recorder.update(epoch, loss, acc)
#         recorder.plot_curve(log_curve_path)

#     # SAVE MODEL
#     torch.save(model.module.projection_head.state_dict(), checkpoint_path)
#     print("\nModel saved →", checkpoint_path)



# # =====================================================
# # ONE EPOCH TRAINING
# # =====================================================
# def train_one_epoch(loader, model, criterion, optimizer, epoch, log_txt):

#     losses = AverageMeter('Loss')
#     top1 = AverageMeter('Acc')
#     progress = ProgressMeter(len(loader), [losses, top1], f"Epoch {epoch}", log_txt)

#     model.train()

#     for i, (images, labels) in enumerate(loader):

#         images = images.cuda()
#         labels = labels.cuda()

#         # Forward
#         logit_scale, img_feats, text_feats = model(image=images)
#         logits = logit_scale * img_feats @ text_feats.T

#         # REAL TARGET
#         loss = criterion(logits, labels)

#         # Accuracy
#         acc1, _ = accuracy(logits, labels, topk=(1, 5))

#         # Update meters
#         losses.update(loss.item(), images.size(0))
#         top1.update(acc1.item(), images.size(0))


#         optimizer.zero_grad()
#         loss.backward()
#         optimizer.step()

#         if i % args.print_freq == 0:
#             progress.display(i)

#     return top1.avg, losses.avg



# # =====================================================
# # UTILITIES
# # =====================================================
# class AverageMeter:
#     def __init__(self, name):
#         self.name = name
#         self.reset()
#     def reset(self):
#         self.val = 0
#         self.avg = 0
#         self.sum = 0
#         self.count = 0
#     def update(self, val, n):
#         self.val = val
#         self.sum += val * n
#         self.count += n
#         self.avg = self.sum / self.count
#     def __str__(self):
#         return f"{self.name}: {self.avg:.4f}"


# class ProgressMeter:
#     def __init__(self, total, meters, prefix, logfile):
#         self.total = total
#         self.meters = meters
#         self.prefix = prefix
#         self.logfile = logfile
#     def display(self, step):
#         msg = f"{self.prefix} [{step}/{self.total}]  " + "  ".join(str(m) for m in self.meters)
#         print(msg)
#         with open(self.logfile, "a") as f:
#             f.write(msg + "\n")


# def accuracy(output, target, topk=(1,)):
#     with torch.no_grad():
#         maxk = max(topk)
#         bs = target.size(0)
#         _, pred = output.topk(maxk, 1, True, True)
#         pred = pred.t()
#         correct = pred.eq(target.reshape(1, -1))
#         out = []
#         for k in topk:
#             correct_k = correct[:k].reshape(-1).float().sum(0)
#             out.append(correct_k * (100.0 / bs))
#         return out



# class RecorderMeter:
#     def __init__(self, epochs):
#         self.losses = np.zeros(epochs)
#         self.acc = np.zeros(epochs)
#     def update(self, epoch, loss, acc):
#         self.losses[epoch] = loss
#         self.acc[epoch] = acc
#     def plot_curve(self, path):
#         plt.figure(figsize=(12, 6))
#         plt.plot(self.acc, label="Accuracy")
#         plt.plot(self.losses, label="Loss")
#         plt.grid()
#         plt.legend()
#         plt.savefig(path)
#         plt.close()



# if __name__ == "__main__":
#     main()

# import argparse
# import os
# os.environ["HF_HOME"] = r"E:\huggingface_cache"
# os.environ["TRANSFORMERS_CACHE"] = r"E:\huggingface_cache"

# import time
# import torch
# import torch.nn as nn
# import torch.nn.parallel
# import torch.backends.cudnn as cudnn
# import torch.optim
# import torch.utils.data
# import torch.utils.data.distributed
# import torchvision.transforms as transforms
# import torchvision.datasets as datasets
# from models.Exp_CLIP import ExpCLIP_Train
# import matplotlib
# matplotlib.use('Agg')
# import matplotlib.pyplot as plt
# import numpy as np
# import datetime
# import warnings
# warnings.filterwarnings("ignore", category=UserWarning)
# import random
# from models.clip import clip
# from models.BLIP2_T5 import *
# from models.Text import *

# os.environ["TOKENIZERS_PARALLELISM"] = "false"

# parser = argparse.ArgumentParser()
# parser.add_argument('--workers', type=int, default=4)
# parser.add_argument('--epochs', type=int, default=8)
# parser.add_argument('--batch-size', type=int, default=32)
# parser.add_argument('--batch-size-test-image', type=int, default=512)
# parser.add_argument('--batch-size-test-video', type=int, default=48)
# parser.add_argument('--lr', type=float, default=1e-2)
# parser.add_argument('--weight-decay', type=float, default=1e-4)
# parser.add_argument('--momentum', type=float, default=0.9)
# parser.add_argument('--print-freq', type=int, default=10)
# parser.add_argument('--milestones', nargs='+', type=int)
# parser.add_argument('--seed', type=int, default=42)
# parser.add_argument('--job-id', type=str, default="default_job")
# parser.add_argument('--instruction', type=str, default="")
# parser.add_argument('--load-model', type=str, default="CLIP_B32")
# args = parser.parse_args()

# # Fix seeds
# random.seed(args.seed)
# np.random.seed(args.seed)
# torch.manual_seed(args.seed)
# torch.cuda.manual_seed(args.seed)
# torch.cuda.manual_seed_all(args.seed)

# now = datetime.datetime.now()
# train_time = now.strftime("%y-%m-%d %H:%M")
# print("Training date: ", train_time)

# print('************************')
# for k, v in vars(args).items():
#     print(k, '=', v)
# print('************************')


# def main():

#     # job id safe
#     job_id = args.job_id if args.job_id is not None else "default_job"

#     # paths
#     log_txt_path = f'./log/{job_id}-log.txt'
#     log_curve_path = f'./log/{job_id}-log.png'
#     checkpoint_path = f'./checkpoint/{job_id}'

#     # dataset path (YOUR PATH)
#     train_data_file_path = r"E:\LLM FYP\Exp-CLIP-main\datasets\CAER-S\train"

#     recorder = RecorderMeter(args.epochs)

#     # Load model
#     model = ExpCLIP_Train(args)

#     # --------------------------------------------------------
#     # Freeze everything, then unfreeze only projection heads
#     # --------------------------------------------------------
#     for p in model.parameters():
#         p.requires_grad = False

#     # Unfreeze CLIP image projection head
#     if hasattr(model, "image_projection"):
#         for p in model.image_projection.parameters():
#             p.requires_grad = True

#     # Optionally unfreeze BLIP text projection (if you want it trainable)
#     if hasattr(model, "blip_text_proj"):
#         for p in model.blip_text_proj.parameters():
#             p.requires_grad = True

#     model = torch.nn.DataParallel(model).cuda()

#     # Loss function
#     criterion = nn.CrossEntropyLoss().cuda()

#     # Optimizer (only projection head(s))
#     optim_params = []
#     optim_params.append({"params": model.module.image_projection.parameters(), "lr": args.lr})
#     # If you also want to train BLIP text projection, uncomment:
#     # if hasattr(model.module, "blip_text_proj"):
#     #     optim_params.append({"params": model.module.blip_text_proj.parameters(), "lr": args.lr})

#     optimizer = torch.optim.SGD(
#         optim_params,
#         lr=args.lr,
#         momentum=args.momentum,
#         weight_decay=args.weight_decay
#     )

#     # Scheduler
#     scheduler = torch.optim.lr_scheduler.MultiStepLR(
#         optimizer,
#         milestones=args.milestones if args.milestones else [],
#         gamma=0.1
#     )

#     cudnn.benchmark = True

#     # Dataset loader
#     train_dataset = datasets.ImageFolder(
#         train_data_file_path,
#         transforms.Compose([
#             transforms.Resize((224, 224)),
#             transforms.ToTensor(),
#         ])
#     )

#     train_loader = torch.utils.data.DataLoader(
#         train_dataset,
#         batch_size=args.batch_size,
#         shuffle=True,
#         num_workers=args.workers,
#         pin_memory=True,
#         drop_last=True
#     )

#     # Training loop
#     for epoch in range(args.epochs):
#         inf = f'******************** {epoch} ********************'
#         start_time = time.time()
#         lr_now = optimizer.state_dict()['param_groups'][0]['lr']

#         with open(log_txt_path, 'a') as f:
#             f.write(inf + '\n')
#             f.write(f'Current learning rate: {lr_now}\n')

#         train_acc, train_loss = train(
#             train_loader, model, criterion, optimizer, epoch, args, log_txt_path)

#         scheduler.step()

#         epoch_time = time.time() - start_time
#         recorder.update(epoch, train_loss, train_acc)
#         recorder.plot_curve(log_curve_path)

#         print(f'The train accuracy: {train_acc.item():.3f}')
#         print(f'An epoch time: {epoch_time:.2f}s')

#         with open(log_txt_path, 'a') as f:
#             f.write(f'The train accuracy: {train_acc.item()}\n')
#             f.write(f'An epoch time: {epoch_time}s\n')

#     # Save projection head only
#     checkpoint_name = checkpoint_path + "-model.pth"
#     torch.save(model.module.image_projection.state_dict(), checkpoint_name)


# def train(train_loader, model, criterion, optimizer, epoch, args, log_txt_path):
#     losses = AverageMeter('Loss', ':.4f')
#     top1 = AverageMeter('Accuracy', ':6.3f')
#     progress = ProgressMeter(len(train_loader), [losses, top1],
#                              prefix=f"Epoch: [{epoch}]",
#                              log_txt_path=log_txt_path)

#     model.train()

#     for i, (images, _) in enumerate(train_loader):
#         images = images.cuda()
#         n = images.size(0)
#         target = torch.arange(n).cuda()

#         logit_scale, image_features, text_features = model(image=images)

#         logits_per_image = logit_scale * image_features @ text_features.T
#         logits_per_text = logit_scale * text_features @ image_features.T

#         loss_vision = criterion(logits_per_image, target)
#         loss_text = criterion(logits_per_text, target)
#         loss = 0.5 * (loss_vision + loss_text)

#         acc1, _ = accuracy(logits_per_image, target, topk=(1, 5))
#         losses.update(loss.item(), n)
#         top1.update(acc1[0], n)

#         optimizer.zero_grad()
#         loss.backward()
#         optimizer.step()

#         if i % args.print_freq == 0:
#             progress.display(i)

#     return top1.avg, losses.avg


# class AverageMeter(object):
#     def __init__(self, name, fmt=':f'):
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
#         fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
#         return fmtstr.format(**self.__dict__)


# class ProgressMeter(object):
#     def __init__(self, num_batches, meters, prefix="", log_txt_path=""):
#         self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
#         self.meters = meters
#         self.prefix = prefix
#         self.log_txt_path = log_txt_path

#     def display(self, batch):
#         entries = [self.prefix + self.batch_fmtstr.format(batch)]
#         entries += [str(meter) for meter in self.meters]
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
#         correct = pred.eq(target.reshape(1, -1).expand_as(pred))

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
#         self.epoch_losses = np.zeros((total_epoch, 2), dtype=np.float32)
#         self.epoch_accuracy = np.zeros((total_epoch, 2), dtype=np.float32)

#     def update(self, idx, train_loss, train_acc):
#         self.epoch_losses[idx, 0] = train_loss * 50
#         self.epoch_accuracy[idx, 0] = train_acc
#         self.current_epoch = idx + 1

#     def plot_curve(self, save_path):
#         title = 'Accuracy / Loss'
#         dpi = 80
#         width, height = 1600, 800
#         figsize = width / float(dpi), height / float(dpi)

#         fig = plt.figure(figsize=figsize)
#         x_axis = np.arange(self.total_epoch)
#         y_axis = np.zeros(self.total_epoch)

#         plt.xlim(0, self.total_epoch)
#         plt.ylim(0, 100)
#         plt.xticks(np.arange(0, self.total_epoch + 1, 1))
#         plt.yticks(np.arange(0, 101, 5))
#         plt.grid()
#         plt.title(title)
#         plt.xlabel('Epoch')
#         plt.ylabel('Accuracy')

#         y_axis[:] = self.epoch_accuracy[:, 0]
#         plt.plot(x_axis, y_axis, color='g', linestyle='-', label='Train-Acc', lw=2)

#         y_axis[:] = self.epoch_losses[:, 0]
#         plt.plot(x_axis, y_axis, color='r', linestyle=':', label='Train-Loss x50', lw=2)

#         plt.legend(loc=4)

#         if save_path:
#             fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
#         plt.close(fig)


# if __name__ == '__main__':
#     main()

import argparse
import os
import time
import torch
import torch.nn as nn
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.optim
import torch.utils.data
import torch.utils.data.distributed
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from models.Exp_CLIP import ExpCLIP_Train 
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import datetime
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
import random
from models.clip import clip
from models.BLIP2_T5 import *
from models.Text import *
os.environ["TOKENIZERS_PARALLELISM"] = "false"

parser = argparse.ArgumentParser()
parser.add_argument('--workers', type=int, default=8)
parser.add_argument('--epochs', type=int, default=50)
parser.add_argument('--batch-size', type=int, default=512)
parser.add_argument('--batch-size-test-image', type=int, default=512)
parser.add_argument('--batch-size-test-video', type=int, default=48)
parser.add_argument('--lr', type=float, default=1e-2)
parser.add_argument('--weight-decay', type=float, default=1e-4)
parser.add_argument('--momentum', type=float, default=0.9)
parser.add_argument('--print-freq', type=int, default=10)
parser.add_argument('--milestones', nargs='+', type=int)
parser.add_argument('--seed', type=int)
parser.add_argument('--job-id', type=str)
parser.add_argument('--instruction', type=str)
parser.add_argument('--load-model', type=str)
args = parser.parse_args()

random.seed(args.seed)  
np.random.seed(args.seed) 
torch.manual_seed(args.seed)
torch.cuda.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)

now = datetime.datetime.now()
train_time = now.strftime("%y-%m-%d %H:%M")
print("Training date: ", train_time)
job_id = args.job_id

print('************************')
for k, v in vars(args).items():
    print(k,'=',v)
print('************************')


def main():

    log_txt_path = './log/' + job_id + '-log.txt'
    log_curve_path = './log/' + job_id + '-log.png'
    checkpoint_path = './checkpoint/' + job_id
    train_data_file_path = '/data/EECS-IoannisLab/datasets/Static_FER_Datasets/CAERS_Face/train'
    recorder = RecorderMeter(args.epochs)

    # create model and load pre_trained parameters
    model = ExpCLIP_Train(args)

    # only open learnable part
    for name, param in model.named_parameters():
        param.requires_grad = False
    for name, param in model.named_parameters():
        if "projection_head" in name:
            param.requires_grad = True  

    model = torch.nn.DataParallel(model).cuda()

    # define loss function (criterion)
    criterion = nn.CrossEntropyLoss().cuda()
    
    # define optimizer
    optimizer = torch.optim.SGD([{"params": model.module.projection_head.parameters(), "lr": args.lr}],
                                lr=args.lr,
                                momentum=args.momentum,
                                weight_decay=args.weight_decay)

    # define scheduler
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=args.milestones, gamma=0.1)
    cudnn.benchmark = True

    # Data loading code
    train_dataset = datasets.ImageFolder(train_data_file_path,
                                         transforms.Compose([transforms.Resize((224, 224)),
                                                             transforms.ToTensor()]))
    train_loader = torch.utils.data.DataLoader(train_dataset,
                                               batch_size=args.batch_size,
                                               shuffle=True,
                                               num_workers=args.workers,
                                               pin_memory=True, 
                                               drop_last=True)

    for epoch in range(0, args.epochs):

        inf = '********************' + str(epoch) + '********************'
        start_time = time.time()
        current_learning_rate = optimizer.state_dict()['param_groups'][0]['lr']
        with open(log_txt_path, 'a') as f:
            f.write(inf + '\n')
            print(inf)
            f.write('Current learning rate: ' + str(current_learning_rate) + '\n')      
            
        # train for one epoch
        train_acc, train_los = train(train_loader, model, criterion, optimizer, epoch, args, log_txt_path)
        scheduler.step()

        # print and save log
        epoch_time = time.time() - start_time
        recorder.update(epoch, train_los, train_acc)
        recorder.plot_curve(log_curve_path)
        print('The train accuracy: {:.3f}'.format(train_acc.item()))
        print('An epoch time: {:.2f}s'.format(epoch_time))
        with open(log_txt_path, 'a') as f:
            f.write('The best accuracy: ' + str(train_acc.item()) + '\n')
            f.write('An epoch time: ' + str(epoch_time) + 's' + '\n')

    #  save model and conduct zero-shot prediction
    checkpoint_name = checkpoint_path + '-model.pth'
    torch.save(model.module.projection_head.state_dict(), checkpoint_name)


def train(train_loader, model, criterion, optimizer, epoch, args, log_txt_path):
    losses = AverageMeter('Loss', ':.4f')
    top1 = AverageMeter('Accuracy', ':6.3f')
    progress = ProgressMeter(len(train_loader),
                             [losses, top1],
                             prefix="Epoch: [{}]".format(epoch),
                             log_txt_path=log_txt_path)

    # switch to train mode
    model.train()

    for i, (images, _) in enumerate(train_loader):

        images = images.cuda()
        n, _, _, _ = images.shape
        target = torch.arange(n).cuda()

        # compute output
        logit_scale, image_features, text_features = model(image=images)
        
        logits_per_image = logit_scale * image_features @ text_features.T
        logits_per_text = logit_scale * text_features @ image_features.T

        loss_vision = criterion(logits_per_image, target)
        loss_text = criterion(logits_per_text, target)
        
        loss = 0.5 * loss_vision + 0.5 * loss_text
        
        # measure accuracy and record loss
        acc1, _ = accuracy(logits_per_image, target, topk=(1, 5))
        losses.update(loss.item(), images.size(0))
        top1.update(acc1[0], images.size(0))

        # compute gradient and do SGD step
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # print loss and accuracy
        if i % args.print_freq == 0:
            progress.display(i)
            
    return top1.avg, losses.avg


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self, name, fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)


class ProgressMeter(object):
    def __init__(self, num_batches, meters, prefix="", log_txt_path=""):
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = meters
        self.prefix = prefix
        self.log_txt_path = log_txt_path

    def display(self, batch):
        entries = [self.prefix + self.batch_fmtstr.format(batch)]
        entries += [str(meter) for meter in self.meters]
        print_txt = '\t'.join(entries)
        print(print_txt)
        with open(self.log_txt_path, 'a') as f:
            f.write(print_txt + '\n')

    def _get_batch_fmtstr(self, num_batches):
        num_digits = len(str(num_batches // 1))
        fmt = '{:' + str(num_digits) + 'd}'
        return '[' + fmt + '/' + fmt.format(num_batches) + ']'


def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        res = []
        for k in topk:
            correct_k = correct[:k].contiguous().view(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


class RecorderMeter(object):
    """Computes and stores the minimum loss value and its epoch index"""
    def __init__(self, total_epoch):
        self.reset(total_epoch)

    def reset(self, total_epoch):
        self.total_epoch = total_epoch
        self.current_epoch = 0
        self.epoch_losses = np.zeros((self.total_epoch, 2), dtype=np.float32)    # [epoch, train/val]
        self.epoch_accuracy = np.zeros((self.total_epoch, 2), dtype=np.float32)  # [epoch, train/val]

    def update(self, idx, train_loss, train_acc):
        self.epoch_losses[idx, 0] = train_loss * 50
        self.epoch_accuracy[idx, 0] = train_acc
        self.current_epoch = idx + 1

    def plot_curve(self, save_path):

        title = 'the accuracy/loss curve of train/val'
        dpi = 80
        width, height = 1600, 800
        legend_fontsize = 10
        figsize = width / float(dpi), height / float(dpi)

        fig = plt.figure(figsize=figsize)
        x_axis = np.array([i for i in range(self.total_epoch)])  # epochs
        y_axis = np.zeros(self.total_epoch)

        plt.xlim(0, self.total_epoch)
        plt.ylim(0, 100)
        interval_y = 5
        interval_x = 1
        plt.xticks(np.arange(0, self.total_epoch + interval_x, interval_x))
        plt.yticks(np.arange(0, 100 + interval_y, interval_y))
        plt.grid()
        plt.title(title, fontsize=20)
        plt.xlabel('the training epoch', fontsize=16)
        plt.ylabel('accuracy', fontsize=16)

        y_axis[:] = self.epoch_accuracy[:, 0]
        plt.plot(x_axis, y_axis, color='g', linestyle='-', label='train-accuracy', lw=2)
        plt.legend(loc=4, fontsize=legend_fontsize)

        y_axis[:] = self.epoch_accuracy[:, 1]
        plt.plot(x_axis, y_axis, color='y', linestyle='-', label='valid-accuracy', lw=2)
        plt.legend(loc=4, fontsize=legend_fontsize)

        y_axis[:] = self.epoch_losses[:, 0]
        plt.plot(x_axis, y_axis, color='g', linestyle=':', label='train-loss-x50', lw=2)
        plt.legend(loc=4, fontsize=legend_fontsize)

        y_axis[:] = self.epoch_losses[:, 1]
        plt.plot(x_axis, y_axis, color='y', linestyle=':', label='valid-loss-x50', lw=2)
        plt.legend(loc=4, fontsize=legend_fontsize)

        if save_path is not None:
            fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
        plt.close(fig)


if __name__ == '__main__':
    main()

    