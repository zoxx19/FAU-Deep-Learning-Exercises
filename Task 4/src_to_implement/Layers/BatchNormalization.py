from Layers.Base import BaseLayer
from Layers.Helpers import compute_bn_gradients
import numpy as np
import sys


class BatchNormalization(BaseLayer):
    def __init__(self, channels):
        super().__init__()
        self.trainable = True
        self.channels = channels
        self.initialize()

        self._gradient_bias = []
        self._gradient_weights = []
        self._optimizer = [] 
        self._bias_optimizer = []

        self.mean = 0
        self.variance = 1
        self.mean_test = 0
        self.variance_test = 1



    def initialize(self, weights_initializer=[], bias_initializer=[]):
        self.bias = np.zeros((self.channels),dtype=float) # beta
        self.weights = np.ones((self.channels),dtype=float) # gamma


    def forward(self, input_tensor, decay=0.8):
        eps = sys.float_info.epsilon
        self.input_tensor = input_tensor
        if input_tensor.ndim == 2:
            axes = (0,)
            shape = (1, input_tensor.shape[1])
        elif input_tensor.ndim == 4:
            axes = (0, 2, 3)
            shape = (1, input_tensor.shape[1], 1, 1)

        current_mean = np.mean(input_tensor, axis=axes)
        current_var  = np.var(input_tensor, axis=axes)

        if self.testing_phase:
            mean, var = self.mean_test, self.variance_test
        else:
            old_mean = current_mean
            old_var = current_var

            self.mean_test = old_mean * decay + (1 - decay) * current_mean
            self.variance_test = old_var * decay + (1 - decay) * current_var

            self.mean = current_mean
            self.variance = current_var

            mean, var = self.mean, self.variance

        mean = mean.reshape(shape)
        var  = var.reshape(shape)

        x_cap = (input_tensor - mean) / np.sqrt(var + eps)
        self.x_cap = x_cap

        w = self.weights.reshape(shape)
        b = self.bias.reshape(shape)
        output = w * x_cap + b

        return output


    def backward(self, error_tensor):
        # Determine if we are in 2D or 4D mode
        is_4d = (error_tensor.ndim == 4)
        if is_4d:
            inp = self.reformat(self.input_tensor)
            err = self.reformat(error_tensor)
            output = compute_bn_gradients(err, inp, self.weights, self.mean, self.variance)
            output = self.reformat(output)

            self.gradient_weights = np.sum(error_tensor * self.x_cap, axis=(0, 2, 3))
            self.gradient_bias = np.sum(error_tensor, axis=(0, 2, 3))
        else:
            output = compute_bn_gradients(error_tensor, self.input_tensor, self.weights, self.mean, self.variance)
            self.gradient_weights = np.sum(error_tensor * self.x_cap, axis=0)
            self.gradient_bias = np.sum(error_tensor,axis=0)

        if self._optimizer:
            self.weights = self._optimizer.calculate_update(self.weights,self.gradient_weights)
        if self._bias_optimizer:
            self.bias = self._bias_optimizer.calculate_update(self.bias,self.gradient_bias)

        return output


    def reformat(self, tensor):
        if tensor.ndim == 4:
            N, C, H, W = tensor.shape
            return (tensor.reshape(N, C, H * W).transpose(0, 2, 1).reshape(N * H * W, C))
        else:
            N, C, H, W = self.input_tensor.shape
            return (tensor.reshape(N, H * W, C).transpose(0, 2, 1).reshape(N, C, H, W))   



    @property
    def gradient_weights(self):
        return self._gradient_weights

    @gradient_weights.setter
    def gradient_weights(self, val):
        self._gradient_weights = val


    @property
    def gradient_bias(self):
        return self._gradient_bias
    @gradient_bias.setter
    def gradient_bias(self, val):
        self._gradient_bias = val


    @property
    def optimizer(self):
        return self._optimizer
    @optimizer.setter
    def optimizer(self, val):
        self._optimizer = val


    @property
    def bias_optimizer(self):
        return self._bias_optimizer
    @bias_optimizer.setter
    def bias_optimizer(self, val):
        self._bias_optimizer = val
 