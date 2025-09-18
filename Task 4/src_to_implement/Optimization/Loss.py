import numpy as np


class CrossEntropyLoss():
    def __init__(self):
        pass

    def forward(self, prediction_tensor, label_tensor):
        self.prediction_tensor = prediction_tensor
        self.label_tensor = label_tensor
        eps = np.finfo(float).eps  
        return -np.sum(label_tensor * np.log(prediction_tensor + eps))

    def backward(self, label_tensor):
        eps = np.finfo(float).eps
        return -label_tensor / (self.prediction_tensor + eps)
    
    
