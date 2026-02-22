import jittor as jt
from jittor import nn, Module
import numpy as np
from PIL import Image


class SoftLoULoss(Module):
    def __init__(self):
        super(SoftLoULoss, self).__init__()

    def IOU(self, pred, mask):
        smooth = 1

        intersection = pred * mask

        intersection_sum = jt.sum(intersection, dims=(1, 2, 3))
        pred_sum = jt.sum(pred, dims=(1, 2, 3))
        target_sum = jt.sum(mask, dims=(1, 2, 3))
        loss = (intersection_sum + smooth) / \
            (pred_sum + target_sum - intersection_sum + smooth)

        loss = 1 - jt.mean(loss)
        return loss

    '''
    def BBOX(self, pred, gt):
        h, w = pred.shape[-2:]

        y = jt.arange(0, h).float32()
        x = jt.arange(0, w).float32()
        y, x = jt.meshgrid(y, x)

        x_mask = (pred * x.unsqueeze(0))
        x_max = x_mask.flatten(1).max(-1)[0]
        x_min = x_mask.masked_fill(~(pred.bool()), 1e8).flatten(1).min(-1)[0]

        y_mask = (pred * y.unsqueeze(0))
        y_max = y_mask.flatten(1).max(-1)[0]
        y_min = y_mask.masked_fill(~(pred.bool()), 1e8).flatten(1).min(-1)[0]

        h1, w1 = gt.shape[-2:]

        y1 = jt.arange(0, h1).float32()
        x1 = jt.arange(0, w1).float32()
        y1, x1 = jt.meshgrid(y, x)

        x1_mask = (gt * x1.unsqueeze(0))
        x1_max = x1_mask.flatten(1).max(-1)[0]
        x1_min = x1_mask.masked_fill(~(gt.bool()), 1e8).flatten(1).min(-1)[0]

        y1_mask = (gt * y1.unsqueeze(0))
        y1_max = y1_mask.flatten(1).max(-1)[0]
        y1_min = y1_mask.masked_fill(~(gt.bool()), 1e8).flatten(1).min(-1)[0]

        loss = (abs(x_min-x1_min)+abs(y_min-y1_min))/2
        return loss

    '''
    def BBOX(self, img, gt):
        listx_pred = []
        listy_pred = []
        listx_gt = []
        listy_gt = []

        pred = img.numpy()
        pred = np.squeeze(pred, axis=0)
        gt = gt.numpy()
        gt = np.squeeze(gt, axis=0)

        xy_pred = np.where(pred > 0.5)
        xy_gt = np.where(gt == 1)

        listx_pred = list(xy_pred)[2]
        listy_pred = list(xy_pred)[3]
        listx_gt = list(xy_gt)[2]
        listy_gt = list(xy_gt)[3]

        x_gt_min = min(listx_gt)
        y_gt_min = min(listy_gt)
        x_pred_min = min(listx_pred)
        y_pred_min = min(listy_pred)

        x_gt_max = max(listx_gt)
        y_gt_max = max(listy_gt)
        x_pred_max = max(listx_pred)
        y_pred_max = max(listy_pred)

        x_gt = (x_gt_max - x_gt_min) / 2
        y_gt = (y_gt_max - y_gt_min) / 2
        x_pred = (x_pred_max - x_pred_min) / 2
        y_pred = (y_pred_max - y_pred_min) / 2

        x = abs(x_pred - x_gt)
        y = abs(y_pred - y_gt)
        loss = x + y

        return loss

    def execute(self, pred, mask):
        pred = jt.sigmoid(pred)

        loss_iou = self.IOU(pred, mask)

        loss = loss_iou

        return loss
