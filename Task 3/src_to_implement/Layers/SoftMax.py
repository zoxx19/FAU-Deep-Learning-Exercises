
import numpy as np
from .Base import BaseLayer

class SoftMax():
    def __init__(self):
        super().__init__()
        self.trainable = False
        

    def forward(self, input_tensor):
        shift_tensor = input_tensor - np.max(input_tensor, axis=1, keepdims=True)
        exp_tensor = np.exp(shift_tensor)
        self.output_tensor = exp_tensor / np.sum(exp_tensor, axis=1, keepdims=True)
        return self.output_tensor

    def backward(self, error_tensor):
        dot = np.sum(error_tensor * self.output_tensor, axis=1, keepdims=True)
        return self.output_tensor * (error_tensor - dot)
