import jittor as jt
from jittor import nn, Module
import jittor.transform as transform

from argparse import ArgumentParser
from tqdm import tqdm
import os
import os.path as ops
import math
import numpy as np
import time
import re
from PIL import Image

from utils.data import IRDSTDataset
from model.metrics import SigmoidMetric, SamplewiseSigmoidMetric, ROCMetric, T_ROCMetric
from model.segmentation import RDIAN

# 使用CUDA
jt.flags.use_cuda = 1


def parse_args():
    # Setting parameters
    parser = ArgumentParser(description='Implement of RDIAN model (Jittor)')
    # Size of images
    parser.add_argument('--crop-size', type=int, default=480, help='crop image size')
    parser.add_argument('--base-size', type=int, default=512, help='base image size')
    # Training parameters
    parser.add_argument('--batch-size', type=int, default=8, help='batch_size for training')
    parser.add_argument('--epochs', type=int, default=300, help='number of epochs')
    parser.add_argument('--warm-up-epochs', type=int, default=0, help='warm up epochs')
    parser.add_argument('--learning_rate', type=float, default=0.005, help='learning rate')

    args = parser.parse_args()
    return args


class test(object):
    def __init__(self, args):
        self.args = args

        ## dataset
        self.test_data_loader = IRDSTDataset(
            args, mode='val',
            batch_size=1, shuffle=False, num_workers=8
        )

        ## model
        self.net = RDIAN()
        self.net.load('params/best.pkl')
        self.net.eval()

        ## folders
        folder_name = '%s_RDIAN' % (time.strftime('%Y-%m-%d-%H-%M-%S', time.localtime(time.time())),)
        self.save_folder = ops.join('testresult/', folder_name)
        self.save_img = ops.join(self.save_folder, 'image')
        if not ops.exists('testresult'):
            os.mkdir('testresult')
        if not ops.exists(self.save_folder):
            os.mkdir(self.save_folder)
        if not ops.exists(self.save_img):
            os.mkdir(self.save_img)

        ## evaluation metrics
        self.iou_metric = SigmoidMetric()
        self.nIoU_metric = SamplewiseSigmoidMetric(1, score_thresh=0.5)
        self.roc = ROCMetric(1, bins=255)
        self.best_iou = 0
        self.best_nIoU = 0

    def testing(self):
        self.iou_metric.reset()
        self.nIoU_metric.reset()

        tbar = tqdm(self.test_data_loader)
        self.names = []
        base_dir = 'datasets/IRSTD-1K/'
        txtfile = 'test.txt'
        self.list_dir = ops.join(base_dir, txtfile)
        with open(self.list_dir, 'r') as f:
            self.names += [line.strip() for line in f.readlines()]

        for i, (data, labels) in enumerate(tbar):
            with jt.no_grad():
                output = self.net(data)
                output1 = output.clone()
                output = jt.sigmoid(output)

                # Convert to PIL image for saving
                img_np = output.numpy().squeeze()  # [H, W]
                img_np = (img_np * 255).clip(0, 255).astype(np.uint8)
                img = Image.fromarray(img_np)

                # save result
                name = self.names[i]
                img_name = name + '.bmp'
                img.save(ops.join(self.save_img, img_name))

            self.iou_metric.update(output1, labels)
            self.nIoU_metric.update(output1, labels)

            pixAcc, IoU = self.iou_metric.get()
            _, nIoU, DR = self.nIoU_metric.get()

            tbar.set_description('  pixAcc:%f, IoU:%f, nIoU:%f, DR:%f'
                                 % (pixAcc, IoU, nIoU, DR))


if __name__ == '__main__':
    args = parse_args()

    test = test(args)
    test.testing()
    print("over")
