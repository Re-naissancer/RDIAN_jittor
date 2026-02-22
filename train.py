import jittor as jt
from jittor import nn, Module, init

from argparse import ArgumentParser
from tqdm import tqdm
import os
import os.path as ops
import math
import numpy as np
import time
import random
import warnings

from utils.data import IRDSTDataset
from utils.lr_scheduler import adjust_learning_rate
from utils.adagrad import Adagrad
from model.segmentation import RDIAN
from model.loss import SoftLoULoss
from model.metrics import SigmoidMetric, SamplewiseSigmoidMetric
import pickle
import csv
from PIL import Image

jt.flags.use_cuda = 1


def parse_args():
    # Setting parameters
    parser = ArgumentParser(description='Implement of RDIAN model (Jittor)')
    # Size of images
    parser.add_argument('--crop-size', type=int, default=480, help='crop image size')
    parser.add_argument('--base-size', type=int, default=512, help='base image size')
    # Training parameters
    parser.add_argument('--batch-size', type=int, default=8, help='batch_size for training')
    parser.add_argument('--epochs', type=int, default=100, help='number of epochs')
    parser.add_argument('--warm-up-epochs', type=int, default=0, help='warm up epochs')
    parser.add_argument('--learning_rate', type=float, default=0.005, help='learning rate')
    parser.add_argument('--random_seed', type=str, default='42', help='0,1,...')

    args = parser.parse_args()
    return args




class Trainer(object):

    def __init__(self, args):
        self.args = args

        ## dataset (Jittor Dataset handles DataLoader internally)
        self.train_data_loader = IRDSTDataset(
            args, mode='train',
            batch_size=args.batch_size, shuffle=True, num_workers=8, drop_last=True
        )
        self.val_data_loader = IRDSTDataset(
            args, mode='val',
            batch_size=1, shuffle=False, num_workers=8
        )

        ## model
        self.net = RDIAN()

        ## initialize weights
        self.weight_init_all()

        ## criterion
        self.criterion = SoftLoULoss()

        ## optimizer (Adagrad, 与PyTorch版本一致)
        self.optimizer = Adagrad(self.net.parameters(), lr=args.learning_rate, weight_decay=1e-4)

        ## evaluation metrics
        self.iou_metric = SigmoidMetric()
        self.nIoU_metric = SamplewiseSigmoidMetric(1, score_thresh=0.5)
        self.best_iou = 0
        self.best_nIoU = 0

        ## folders
        folder_name = '%s_RDIAN' % (time.strftime('SBC%Y-%m-%d-%H-%M-%S', time.localtime(time.time())))
        self.save_folder = ops.join('resultmydata/', folder_name)
        self.save_pth = ops.join(self.save_folder, 'checkpoint')
        if not ops.exists('resultmydata'):
            os.mkdir('resultmydata')
        if not ops.exists(self.save_folder):
            os.mkdir(self.save_folder)
        if not ops.exists(self.save_pth):
            os.mkdir(self.save_pth)

        ## CSV log for metrics comparison
        self.csv_path = ops.join(self.save_folder, 'metrics.csv')
        with open(self.csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['epoch', 'lr', 'train_loss', 'eval_loss',
                             'pixAcc', 'IoU', 'nIoU', 'DR',
                             'best_IoU', 'best_nIoU'])

        ## visualization folder
        self.vis_folder = ops.join(self.save_folder, 'vis')
        if not ops.exists(self.vis_folder):
            os.mkdir(self.vis_folder)

        ## Print info
        print('folder: %s' % self.save_folder)
        print('Args: %s' % args)

    def training(self, epoch):
        # training step
        losses = []
        self.net.train()
        self.iou_metric.reset()

        tbar = tqdm(self.train_data_loader)
        for i, (data, masks) in enumerate(tbar):
            output = self.net(data)
            loss = self.criterion(output, masks)

            self.optimizer.step(loss)

            losses.append(loss.item())
            current_lr = self.optimizer.param_groups[0].get('lr', self.optimizer.lr)
            tbar.set_description('Epoch:%3d, lr:%f, train loss:%f'
                                 % (epoch, current_lr, np.mean(losses)))

        adjust_learning_rate(self.optimizer, epoch, args.epochs, args.learning_rate,
                             args.warm_up_epochs, 1e-6)

        return np.mean(losses), current_lr

    def validation(self, epoch, train_loss, lr):
        self.iou_metric.reset()
        self.nIoU_metric.reset()
        eval_losses = []
        self.net.eval()
        tbar = tqdm(self.val_data_loader)
        vis_saved = 0  # count of saved visualizations this epoch
        for i, (data, masks) in enumerate(tbar):
            with jt.no_grad():
                output = self.net(data)

            loss = self.criterion(output, masks)
            eval_losses.append(loss.item())

            self.iou_metric.update(output, masks)
            self.nIoU_metric.update(output, masks)
            pixAcc, IoU = self.iou_metric.get()
            _, nIoU, DR = self.nIoU_metric.get()

            tbar.set_description('  Epoch:%3d, eval loss:%f, pixAcc:%f, IoU:%f, nIoU:%f'
                                 % (epoch, np.mean(eval_losses), pixAcc, IoU, nIoU))

            # Save visualization for first 3 samples every 10 epochs
            if epoch % 10 == 0 and vis_saved < 3:
                self._save_vis(epoch, i, data, masks, output)
                vis_saved += 1

        pth_name = 'Epoch-%3d_pixAcc-%4f_IoU-%.4f_nIoU-%.4f.pkl' % (epoch, pixAcc, IoU, nIoU)
        if IoU > self.best_iou:
            self.net.save(ops.join(self.save_pth, pth_name))
            self.best_iou = IoU
        if nIoU > self.best_nIoU:
            self.net.save(ops.join(self.save_pth, pth_name))
            self.best_nIoU = nIoU

        # Write metrics to CSV
        with open(self.csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch, lr, train_loss, np.mean(eval_losses),
                             pixAcc, IoU, nIoU, DR,
                             self.best_iou, self.best_nIoU])

        # Also write to human-readable log
        with open(ops.join(self.save_folder, 'loss_log.txt'), 'a') as log_file:
            log_file.write('Epoch:%3d, lr:%f, train_loss:%f, eval_loss:%f, '
                           'pixAcc:%f, IoU:%f, nIoU:%f, DR:%f\n'
                           % (epoch, lr, train_loss, np.mean(eval_losses),
                              pixAcc, IoU, nIoU, DR))

        return np.mean(eval_losses), pixAcc, IoU, nIoU, DR

    def _save_vis(self, epoch, idx, data, masks, output):
        """Save input / GT mask / predicted mask side by side."""
        # data: [1, 1, H, W], masks: [1, 1, H, W], output: [1, 1, H, W]
        img_np = data[0, 0].numpy()
        mask_np = masks[0, 0].numpy()
        # Apply sigmoid to get probability map
        pred_np = (1.0 / (1.0 + np.exp(-output[0, 0].numpy())))

        # Normalize input image to [0, 255]
        img_np = ((img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-8) * 255).astype(np.uint8)
        mask_np = (mask_np * 255).astype(np.uint8)
        pred_np = (pred_np * 255).astype(np.uint8)

        # Concatenate horizontally: input | GT | prediction
        vis = np.concatenate([img_np, mask_np, pred_np], axis=1)
        vis_img = Image.fromarray(vis, mode='L')
        vis_img.save(ops.join(self.vis_folder, 'epoch%d_sample%d.png' % (epoch, idx)))

    def weight_init_all(self):
        for m in self.net.modules():
            if isinstance(m, nn.Conv2d):
                init.gauss_(m.weight, mean=0, std=0.02)
            elif isinstance(m, nn.BatchNorm):
                init.gauss_(m.weight, mean=1.0, std=0.02)
                init.gauss_(m.bias, mean=0, std=1.0)


if __name__ == '__main__':
    args = parse_args()

    trainer = Trainer(args)

    print("Warming up operators (one-time compilation)...")

    dummy_train = jt.zeros((args.batch_size, 1, args.crop_size, args.crop_size))
    dummy_mask_train = jt.zeros((args.batch_size, 1, args.crop_size, args.crop_size))
    trainer.net.train()
    out = trainer.net(dummy_train)
    loss = trainer.criterion(out, dummy_mask_train)
    trainer.optimizer.step(loss)
    jt.sync_all()
    jt.gc()

    dummy_val = jt.zeros((1, 1, args.base_size, args.base_size))
    dummy_mask_val = jt.zeros((1, 1, args.base_size, args.base_size))
    trainer.net.eval()
    with jt.no_grad():
        out = trainer.net(dummy_val)
        _ = trainer.criterion(out, dummy_mask_val)
    jt.sync_all()
    jt.gc()

    for pg in trainer.optimizer.param_groups:
        pg['sum'] = [jt.zeros(p.shape) for p in pg['params']]
    trainer.weight_init_all()

    for m in trainer.net.modules():
        if isinstance(m, nn.BatchNorm):
            m.running_mean = jt.zeros(m.running_mean.shape)
            m.running_var = jt.ones(m.running_var.shape)
            m.num_batches_tracked = jt.zeros(m.num_batches_tracked.shape) if hasattr(m, 'num_batches_tracked') else None

    print("Warmup done. Starting training...")

    for epoch in range(1, args.epochs + 1):
        train_loss, lr = trainer.training(epoch)
        trainer.validation(epoch, train_loss, lr)

    print('Best IoU: %.5f, best nIoU: %.5f' % (trainer.best_iou, trainer.best_nIoU))
