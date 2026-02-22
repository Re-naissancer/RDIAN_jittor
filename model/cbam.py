import jittor as jt
from jittor import nn, Module
import math


class BasicConv(Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1, groups=1, relu=True, bn=True, bias=False):
        super(BasicConv, self).__init__()
        self.out_channels = out_planes
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        self.bn = nn.BatchNorm(out_planes, eps=1e-5, momentum=0.01, affine=True) if bn else None
        self.relu = nn.ReLU() if relu else None

    def execute(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x


class Flatten(Module):
    def execute(self, x):
        return x.reshape(x.shape[0], -1)


class ChannelGate(Module):
    def __init__(self, gate_channels, reduction_ratio=16, pool_types=['avg', 'max']):
        super(ChannelGate, self).__init__()
        self.gate_channels = gate_channels
        self.mlp = nn.Sequential(
            Flatten(),
            nn.Linear(gate_channels, gate_channels // reduction_ratio),
            nn.ReLU(),
            nn.Linear(gate_channels // reduction_ratio, gate_channels)
        )
        self.pool_types = pool_types

    def execute(self, x):
        channel_att_sum = None
        for pool_type in self.pool_types:
            if pool_type == 'avg':
                avg_pool = x.mean(dim=3, keepdims=True).mean(dim=2, keepdims=True)
                channel_att_raw = self.mlp(avg_pool)
            elif pool_type == 'max':
                b, c, h, w = x.shape
                max_pool = x.reshape(b, c, -1).max(dim=2)
                max_pool = max_pool.unsqueeze(2).unsqueeze(3)
                channel_att_raw = self.mlp(max_pool)
            elif pool_type == 'lp':
                continue
            elif pool_type == 'lse':
                lse_pool = logsumexp_2d(x)
                channel_att_raw = self.mlp(lse_pool)

            if channel_att_sum is None:
                channel_att_sum = channel_att_raw
            else:
                channel_att_sum = channel_att_sum + channel_att_raw

        scale = jt.sigmoid(channel_att_sum).unsqueeze(2).unsqueeze(3)
        return x * scale


def logsumexp_2d(tensor):
    tensor_flatten = tensor.reshape(tensor.shape[0], tensor.shape[1], -1)
    s = jt.max(tensor_flatten, dim=2, keepdims=True)
    outputs = s + (tensor_flatten - s).exp().sum(dim=2, keepdims=True).log()
    return outputs


class ChannelPool(Module):
    def execute(self, x):
        max_val = x.max(dim=1, keepdims=True)
        mean_val = x.mean(dim=1, keepdims=True)
        return jt.concat([max_val, mean_val], dim=1)


class SpatialGate(Module):
    def __init__(self):
        super(SpatialGate, self).__init__()
        kernel_size = 7
        self.compress = ChannelPool()
        self.spatial = BasicConv(2, 1, kernel_size, stride=1, padding=(kernel_size - 1) // 2, relu=False)

    def execute(self, x):
        x_compress = self.compress(x)
        x_out = self.spatial(x_compress)
        scale = jt.sigmoid(x_out)
        return x * scale


class CBAM(Module):
    def __init__(self, gate_channels, reduction_ratio=16, pool_types=['avg', 'max'], no_spatial=False):
        super(CBAM, self).__init__()
        self.ChannelGate = ChannelGate(gate_channels, reduction_ratio, pool_types)
        self.SpatialGate = SpatialGate()

    def execute(self, x):
        x_out = self.ChannelGate(x)
        x_out = self.SpatialGate(x_out)
        return x_out
