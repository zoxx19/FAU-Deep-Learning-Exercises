import numpy as np


class Optimizer:
    def __init__(self):
        self.regularizer = []

    def add_regularizer(self, regularizer):
        self.regularizer = regularizer

class Sgd(Optimizer):
    def __init__(self, learning_rate: float):
        super().__init__()
        self.learning_rate = learning_rate
        pass

    def calculate_update(self,weight_tensor, gradient_tensor):

        if self.regularizer:
            weight_tensor = weight_tensor - self.learning_rate * self.regularizer.calculate_gradient(weight_tensor)

        return weight_tensor - self.learning_rate * gradient_tensor  
    
class SgdWithMomentum(Optimizer):
    def __init__(self, learning_rate: float, momentum: float):
        super().__init__()
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.velocity = None
        pass

    def calculate_update(self, weight_tensor, gradient_tensor):
        if self.velocity is None:
            self.velocity = np.zeros_like(weight_tensor)
        self.velocity = self.momentum * self.velocity - self.learning_rate * gradient_tensor

        if self.regularizer:
            weight_tensor = weight_tensor - self.learning_rate * self.regularizer.calculate_gradient(weight_tensor)

        return weight_tensor + self.velocity
    
class Adam(Optimizer):
    def __init__(self, learning_rate: float, mu: float, rho: float):
        super().__init__()
        self.learning_rate = learning_rate
        self.mu = mu  
        self.rho = rho  
        self.v = None  
        self.r = None 
        self.t = 0  
        self.epsilon = 1e-8  

    def calculate_update(self, weight_tensor, gradient_tensor):
        if self.v is None:
            self.v = np.zeros_like(weight_tensor)
            self.r = np.zeros_like(weight_tensor)

        self.t += 1
        self.v = self.mu * self.v + (1 - self.mu) * gradient_tensor
        self.r = self.rho * self.r + (1 - self.rho) * (gradient_tensor ** 2)
        v_hat = self.v / (1 - self.mu ** self.t)
        r_hat = self.r / (1 - self.rho ** self.t)

        update = self.learning_rate * v_hat / (np.sqrt(r_hat) + self.epsilon)
        
        if self.regularizer:
            weight_tensor = weight_tensor - self.learning_rate * self.regularizer.calculate_gradient(weight_tensor)

        return weight_tensor - update