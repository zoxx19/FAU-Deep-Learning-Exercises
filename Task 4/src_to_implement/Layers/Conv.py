import numpy as np
from Layers.Base import BaseLayer
from scipy import signal
import copy

class Conv(BaseLayer):
    def __init__(self, stride_shape, convolution_shape , num_kernels):
        super().__init__()
        self.stride_shape = stride_shape
        self.convolution_shape = convolution_shape
        self.num_kernels = num_kernels
        self.trainable = True
        self.weights = np.random.uniform(0,1,(self.num_kernels, *self.convolution_shape)) 
        self.bias = np.random.uniform(0,1,(self.num_kernels)) 
        self._optimizer = []
        self.gradient_weights = []
        self.gradient_bias = []
        

    def stride(self, output_tensor):
        is_2d = len(self.convolution_shape) == 3

        if is_2d:
            stride_y, stride_x = self.stride_shape
            return output_tensor[:, :, ::stride_y, ::stride_x]
        else:
            stride = self.stride_shape[0]
            return output_tensor[:, :, ::stride]


    def Upsample(self, input_tensor, out_shape):
        upsampled_tensor = np.zeros(out_shape)
        
        if len(out_shape) == 2:
            stride_y, stride_x = self.stride_shape
            upsampled_tensor[::stride_y, ::stride_x] = input_tensor
        else:
            stride = self.stride_shape[0]
            upsampled_tensor[::stride] = input_tensor

        return upsampled_tensor
    

 
    def forward(self, input_tensor):

        batch_size, in_channels, *spatial_dims = input_tensor.shape
        self.prev_input = input_tensor 

        output = np.empty((batch_size, self.num_kernels, *spatial_dims),
                        dtype=input_tensor.dtype)

        for b in range(batch_size):
            for k in range(self.num_kernels):
                acc = sum(
                    signal.correlate(input_tensor[b, c],
                                    self.weights[k, c],
                                    mode="same")
                    for c in range(in_channels)
                )
                output[b, k] = acc + self.bias[k]

        output = self.stride(output)
        return output  
    
    

    def pad(self, input_tensor):
        kernel_dims = np.array(self.convolution_shape[1:])
        pad_before = np.floor(kernel_dims / 2).astype(int)
        pad_after = kernel_dims - pad_before - 1  

        if len(kernel_dims) == 2: 
            pad_width = [
                (0, 0), 
                (0, 0),  
                (pad_before[0], pad_after[0]),  
                (pad_before[1], pad_after[1])   
            ]
        else:  
            pad_width = [
                (0, 0),  
                (0, 0),
                (pad_before[0], pad_after[0])  
            ]

        return np.pad(input_tensor, pad_width=pad_width, mode='constant', constant_values=0)

    def backward(self, error_tensor):
        self.gradient_weights = np.zeros(self.weights.shape)
        if (len(self.convolution_shape)==3):
            axis = (0,2,3)
        else:
            axis = (0,2)
        self.gradient_bias = np.sum(error_tensor, axis=axis)
        new_error_tensor = np.zeros(self.prev_input.shape)
        channels = self.prev_input.shape[1]
        padded_input = self.pad(self.prev_input)

        for batchIndx in range(self.prev_input.shape[0]):
            for kernelNum in range(self.num_kernels):
                for ii in range(channels):
                    upsampled_error = self.Upsample(error_tensor[batchIndx, kernelNum], self.prev_input.shape[2:])
                    out_w = signal.correlate(padded_input[batchIndx, ii], upsampled_error, "valid")
                    self.gradient_weights[kernelNum, ii] += out_w

                    out_err = signal.convolve(upsampled_error, self.weights[kernelNum, ii], "same")
                    new_error_tensor[batchIndx, ii] += out_err

        if  self._optimizer != []:
            self.weights = self._optimizer[0].calculate_update(self.weights, self.gradient_weights)
            self.bias = self._optimizer[1].calculate_update(self.bias, self.gradient_bias)
        return new_error_tensor



    def initialize(self, weights_initializer, bias_initializer):
        fan_in = np.prod(self.convolution_shape)
        fan_out = self.num_kernels * np.prod(self.convolution_shape[1:])
        self.weights = weights_initializer.initialize(self.weights.shape, fan_in, fan_out)
        self.bias = bias_initializer.initialize(self.bias.shape, fan_in, fan_out)


    @property
    def optimizer(self):
        return self._optimizer

    @optimizer.setter
    def optimizer(self, value):
        weight_opt = copy.deepcopy(value)
        bias_opt = copy.deepcopy(value)
        self._optimizer = [weight_opt, bias_opt]