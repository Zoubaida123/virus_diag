import numpy as np
from .model import Model
from .optimizer import SGDOptimizer

class LogisticRegression(Model):
    def __init__(self, lr=0.01, epochs=1000):
        self.weights = None
        self.bias = 0
        self.optimizer = SGDOptimizer(lr)
        self.epochs = epochs

    def _sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def train(self, X, y):
        n, d = X.shape
        self.weights = np.zeros(d)
        for _ in range(self.epochs):
            z = X.dot(self.weights) + self.bias
            pred = self._sigmoid(z)
            dw = (1/n) * X.T.dot(pred - y)
            db = (1/n) * np.sum(pred - y)
            self.weights = self.optimizer.step(self.weights, dw)
            self.bias -= self.optimizer.lr * db

    def predict(self, X):
        X = np.array(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return self._sigmoid(X.dot(self.weights) + self.bias)