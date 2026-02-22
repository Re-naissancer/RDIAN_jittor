import jittor as jt
from jittor import nn
from jittor.dataset import Dataset
import jittor.transform as transform

from PIL import Image, ImageOps, ImageFilter
import os.path as osp
import sys
import random
import numpy as np


class IRDSTDataset(Dataset):
    def __init__(self, args, mode='train', batch_size=1, shuffle=False, num_workers=0, drop_last=False):
        super(IRDSTDataset, self).__init__()

        # path of dataset
        base_dir = 'datasets/IRSTD-1K/'

        # list of images in dataset
        if mode == 'train':
            txtfile = 'train.txt'
        elif mode == 'val':
            txtfile = 'test.txt'

        self.list_dir = osp.join(base_dir, txtfile)
        self.imgs_dir = osp.join(base_dir, 'images')
        self.mask_dir = osp.join(base_dir, 'masks')

        self.names = []
        with open(self.list_dir, 'r') as f:
            self.names += [line.strip() for line in f.readlines()]

        self.mode = mode
        self.crop_size = args.crop_size
        self.base_size = args.base_size

        self.img_mean = [-0.1246]
        self.img_std = [1.0923]

        # Set Jittor dataset attributes
        self.total_len = len(self.names)
        self.set_attrs(
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            drop_last=drop_last,
            total_len=self.total_len
        )

    def __getitem__(self, i):
        name = self.names[i]
        img_path = self.imgs_dir + '/' + name + '.png'
        mask_path = self.mask_dir + '/' + name + '.png'

        img = Image.open(img_path).convert('L')
        mask = Image.open(mask_path).convert('1')

        if self.mode == 'train':
            img, mask = self._sync_transform(img, mask)
        elif self.mode == 'val':
            img, mask = self._testval_sync_transform(img, mask)
        else:
            raise ValueError("Unknown self.mode")

        # Convert PIL to numpy array (ToTensor equivalent)
        img = np.array(img).astype('float32') / 255.0
        if img.ndim == 2:
            img = img[np.newaxis, :]  # [1, H, W]

        # Normalize
        img = (img - self.img_mean[0]) / self.img_std[0]

        mask = np.array(mask).astype('float32')
        if mask.ndim == 2:
            mask = mask[np.newaxis, :]  # [1, H, W]

        return img, mask

    def _sync_transform(self, img, mask):
        # random mirror
        if random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)

        crop_size = self.crop_size
        # random scale (short edge)
        long_size = random.randint(int(self.base_size * 0.5), int(self.base_size * 2.0))
        w, h = img.size
        if h > w:
            oh = long_size
            ow = int(1.0 * w * long_size / h + 0.5)
            short_size = ow
        else:
            ow = long_size
            oh = int(1.0 * h * long_size / w + 0.5)
            short_size = oh
        img = img.resize((ow, oh), Image.BILINEAR)
        mask = mask.resize((ow, oh), Image.NEAREST)

        # pad crop
        if short_size < crop_size:
            padh = crop_size - oh if oh < crop_size else 0
            padw = crop_size - ow if ow < crop_size else 0
            img = ImageOps.expand(img, border=(0, 0, padw, padh), fill=0)
            mask = ImageOps.expand(mask, border=(0, 0, padw, padh), fill=0)

        # random crop crop_size
        w, h = img.size
        x1 = random.randint(0, w - crop_size)
        y1 = random.randint(0, h - crop_size)
        img = img.crop((x1, y1, x1 + crop_size, y1 + crop_size))
        mask = mask.crop((x1, y1, x1 + crop_size, y1 + crop_size))

        return img, mask

    def _val_sync_transform(self, img, mask):
        outsize = self.crop_size
        short_size = outsize
        w, h = img.size
        if w > h:
            oh = short_size
            ow = int(1.0 * w * oh / h)
        else:
            ow = short_size
            oh = int(1.0 * h * ow / w)
        img = img.resize((ow, oh), Image.BILINEAR)
        mask = mask.resize((ow, oh), Image.NEAREST)

        return img, mask

    def _testval_sync_transform(self, img, mask):
        base_size = self.base_size
        img = img.resize((base_size, base_size), Image.BILINEAR)
        mask = mask.resize((base_size, base_size), Image.NEAREST)

        return img, mask
