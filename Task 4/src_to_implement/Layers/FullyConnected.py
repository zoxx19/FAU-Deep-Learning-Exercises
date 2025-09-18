from .Base import BaseLayer
import numpy as np

class FullyConnected(BaseLayer):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.trainable = True
        self.input_size = input_size
        self.output_size = output_size

        self.weights = np.random.uniform(0, 1, (input_size + 1, output_size))
        self._optimizer = None

        self.input_tensor = None
        self.gradient_weights = None

    def forward(self, input_tensor):
        batch_size = input_tensor.shape[0]
        bias_column = np.ones((batch_size, 1))
        augmented_input = np.concatenate((input_tensor, bias_column), axis=1)

        self.input_tensor = augmented_input
        return np.dot(self.input_tensor, self.weights)

    @property
    def optimizer(self):
        return self._optimizer

    @optimizer.setter
    def optimizer(self, optimizer):
        self._optimizer = optimizer

    def backward(self, error_tensor):
        self.gradient_weights = np.dot(self.input_tensor.T, error_tensor)
        input_gradient = np.dot(error_tensor, self.weights.T[:, :-1])  

        if self.optimizer:
            self.weights = self.optimizer.calculate_update(self.weights, self.gradient_weights)

        return input_gradient
    
    def initialize(self, weights_initializer, bias_initializer):
        self.weights[:-1] = weights_initializer.initialize(
            (self.input_size, self.output_size), self.input_size, self.output_size
        )
        self.weights[-1] = bias_initializer.initialize(
            (self.output_size,), 1, self.output_size
        )

    


      