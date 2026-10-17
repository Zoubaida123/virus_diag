import numpy as np
from .model import Model

class NeuralNetwork(Model):
    def __init__(self, input_dim=6, hidden_dim=8):
        self.W1 = np.random.randn(input_dim, hidden_dim) * 0.1
        self.b1 = np.zeros(hidden_dim)
        self.W2 = np.random.randn(hidden_dim, 1) * 0.1
        self.b2 = 0

    def _sigmoid(self, x): return 1/(1+np.exp(-x))
    def _relu(self, x): return np.maximum(0, x)

    def train(self, X, y, epochs=500, lr=0.01):
        for _ in range(epochs):
            # forward
            h = self._relu(X.dot(self.W1) + self.b1)
            out = self._sigmoid(h.dot(self.W2) + self.b2).ravel()
            # backward simplifié
            dh = (out - y)[:, None] * self.W2.T
            dh[h==0] = 0
            self.W2 -= lr * h.T.dot((out - y)[:, None]) / len(X)
            self.W1 -= lr * X.T.dot(dh) / len(X)

    def predict(self, X):
        X = np.array(X)
        if X.ndim == 1: X = X.reshape(1, -1)
        h = self._relu(X.dot(self.W1) + self.b1)
        return self._sigmoid(h.dot(self.W2) + self.b2).ravel()