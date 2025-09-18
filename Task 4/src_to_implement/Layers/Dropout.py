from Layers.Base import BaseLayer
import numpy as np

class Dropout(BaseLayer):
     def __init__(self, probability):
         super().__init__()
         self.probability = probability
         self.mask = None
         self.trainable = False
    
     def forward(self, input_tensor):
           if self.testing_phase:  # inference mode set by BaseLayer
               return input_tensor
           else:
               self._mask = (np.random.rand(*input_tensor.shape) < self.probability) / self.probability
               return input_tensor * self._mask

     def backward(self, error_tensor):
           return error_tensor * self._mask
