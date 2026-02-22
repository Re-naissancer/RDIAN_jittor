import jittor as jt
from jittor import nn, Module
import math


class Conv_d11(Module):
    def __init__(self):
        super(Conv_d11, self).__init__()
        kernel = [[-1, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0],
                  [0, 0, 1, 0, 0],
                  [0, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0]]
        self.weight = jt.array(kernel).float32().reshape(1, 1, 5, 5).stop_grad()

    def execute(self, input):
        return nn.conv2d(input, self.weight, padding=2)


class Conv_d12(Module):
    def __init__(self):
        super(Conv_d12, self).__init__()
        kernel = [[0, 0, -1, 0, 0],
                  [0, 0, 0, 0, 0],
                  [0, 0, 1, 0, 0],
                  [0, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0]]
        self.weight = jt.array(kernel).float32().reshape(1, 1, 5, 5).stop_grad()

    def execute(self, input):
        return nn.conv2d(input, self.weight, padding=2)


class Conv_d13(Module):
    def __init__(self):
        super(Conv_d13, self).__init__()
        kernel = [[0, 0, 0, 0, -1],
                  [0, 0, 0, 0, 0],
                  [0, 0, 1, 0, 0],
                  [0, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0]]
        self.weight = jt.array(kernel).float32().reshape(1, 1, 5, 5).stop_grad()

    def execute(self, input):
        return nn.conv2d(input, self.weight, padding=2)


class Conv_d14(Module):
    def __init__(self):
        super(Conv_d14, self).__init__()
        kernel = [[0, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0],
                  [0, 0, 1, 0, -1],
                  [0, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0]]
        self.weight = jt.array(kernel).float32().reshape(1, 1, 5, 5).stop_grad()

    def execute(self, input):
        return nn.conv2d(input, self.weight, padding=2)


class Conv_d15(Module):
    def __init__(self):
        super(Conv_d15, self).__init__()
        kernel = [[0, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0],
                  [0, 0, 1, 0, 0],
                  [0, 0, 0, 0, 0],
                  [0, 0, 0, 0, -1]]
        self.weight = jt.array(kernel).float32().reshape(1, 1, 5, 5).stop_grad()

    def execute(self, input):
        return nn.conv2d(input, self.weight, padding=2)


class Conv_d16(Module):
    def __init__(self):
        super(Conv_d16, self).__init__()
        kernel = [[0, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0],
                  [0, 0, 1, 0, 0],
                  [0, 0, 0, 0, 0],
                  [0, 0, -1, 0, 0]]
        self.weight = jt.array(kernel).float32().reshape(1, 1, 5, 5).stop_grad()

    def execute(self, input):
        return nn.conv2d(input, self.weight, padding=2)


class Conv_d17(Module):
    def __init__(self):
        super(Conv_d17, self).__init__()
        kernel = [[0, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0],
                  [0, 0, 1, 0, 0],
                  [0, 0, 0, 0, 0],
                  [-1, 0, 0, 0, 0]]
        self.weight = jt.array(kernel).float32().reshape(1, 1, 5, 5).stop_grad()

    def execute(self, input):
        return nn.conv2d(input, self.weight, padding=2)


class Conv_d18(Module):
    def __init__(self):
        super(Conv_d18, self).__init__()
        kernel = [[0, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0],
                  [-1, 0, 1, 0, 0],
                  [0, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0]]
        self.weight = jt.array(kernel).float32().reshape(1, 1, 5, 5).stop_grad()

    def execute(self, input):
        return nn.conv2d(input, self.weight, padding=2)
