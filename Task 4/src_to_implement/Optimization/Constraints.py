import numpy as np

class L1_Regularizer:
    def __init__(self, alpha):
        self.alpha = alpha
    
    def calculate_gradient(self, weights):
        output = self.alpha * np.sign(weights)
        return output

    def norm(self, weights):
        output = self.alpha * np.sum(np.abs(weights))
        return output
    

class L2_Regularizer:
    def __init__(self, alpha):
        self.alpha = alpha

    def calculate_gradient(self, weights):
        return self.alpha * weights

    def norm(self, weights):
        return self.alpha * np.sum(weights ** 2)