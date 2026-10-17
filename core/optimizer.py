import numpy as np

class SGDOptimizer:
    def __init__(self, lr=0.01):
        self.lr = lr
    
    def step(self, weights, grad):
        return weights - self.lr * grad