import copy
from Layers.Base import BaseLayer

class NeuralNetwork:
    def __init__(self, optimizer, weight_initializer, bias_initializer):
        self.weights_initializer = copy.deepcopy(weight_initializer)
        self.bias_initializer = copy.deepcopy(bias_initializer)
        self.optimizer = optimizer
        self.loss = []  
        self.layers = [] 
        self.data_layer = None  
        self.loss_layer = None  
        self.label_tensor = None
        self.input_tensor = None

    def append_layer(self, layer):
        if layer.trainable:
            layer.initialize(self.weights_initializer, self.bias_initializer)
            layer.optimizer = copy.deepcopy(self.optimizer)
        self.layers.append(layer)

    def forward(self):
        self.input_tensor, self.label_tensor = self.data_layer.next()
        for layer in self.layers:
            layer.testing_phase = False
            self.input_tensor = layer.forward(self.input_tensor)
        loss = self.loss_layer.forward(self.input_tensor, self.label_tensor)

        if self.optimizer.regularizer:
            loss += self.optimizer.regularizer.norm(loss)

        return loss

    def backward(self):
        error_tensor = self.loss_layer.backward(self.label_tensor)
        for layer in reversed(self.layers):
            error_tensor = layer.backward(error_tensor)

    def train(self, iterations):
        for i in range(iterations):
            loss = self.forward()
            self.backward()
            self.loss.append(loss)

    def test(self, input_tensor):
        for layer in self.layers:
            layer.testing_phase = True
            input_tensor = layer.forward(input_tensor)
        return input_tensor  
